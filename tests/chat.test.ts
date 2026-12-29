import { describe, expect, it, vi } from 'vitest'

import { createApp } from '../src/app.ts'
import { ChatRequestSchema, FeedbackSchema, MAX_GENERATED_ANSWER_CHARS, SavedChatSchema } from '../src/contracts.ts'
import { advanceHistory } from '../src/conversation.ts'
import { ProviderError, ProviderTimeoutError } from '../src/errors.ts'
import type { MemoAnswer, SessionState } from '../src/HomoeoLM.ts'
import { ChatService, type HomoeoLMEngine } from '../src/service.ts'
import { fakeAccounts } from './fakes.ts'

const request = (input: Record<string, unknown>) => ChatRequestSchema.parse(input)

class StubEngine implements HomoeoLMEngine {
  readonly modelName = 'google/gemma-4-26b-a4b-it'
  calls: { query: string; state: SessionState; mode: string | undefined }[] = []
  compactions: { historyLength: number; summary: string | undefined }[] = []
  pieces = ["Allen's Keynotes notes ", 'restlessness and thirst.']
  summaryReply = 'Earlier, the user asked about Nux vomica.'
  failure: unknown = null

  async answer(
    query: string,
    state: SessionState,
    options?: {
      mode?: 'fast' | 'deep' | undefined
      onProgress?: ((stage: string) => void) | undefined
      onToken?: ((chunk: string) => void) | undefined
      signal?: AbortSignal | undefined
    },
  ): Promise<MemoAnswer> {
    this.calls.push({ query, state, mode: options?.mode })
    if (this.failure) throw this.failure
    options?.onProgress?.('Grounding query…')
    options?.onProgress?.('Synthesizing answer…')
    for (const piece of this.pieces) options?.onToken?.(piece)
    return {
      queryType: 'remedy_query',
      answer: this.pieces.join(''),
      followUpQuestions: [],
      booksCited: ["Allen's Keynotes and Characteristics"],
      candidateRemedies: ['Arsenicum album'],
      crossBookDeductions: [],
      trace: { rounds: [], knownFacts: [], accumulatedClues: [] },
    }
  }

  async compact(input: { history: readonly unknown[]; summary?: string | undefined }): Promise<string> {
    this.compactions.push({ historyLength: input.history.length, summary: input.summary })
    if (this.failure) throw this.failure
    return this.summaryReply
  }
}

it('passes mode and fresh per-request session state and emits empty sources', async () => {
  const engine = new StubEngine()
  const service = new ChatService({ engine })
  const events: string[] = []

  const response = await service.chat(
    request({
      message: 'Tell me about Arsenicum album',
      history: [{ role: 'user', content: 'Previous question' }],
      summary: 'Earlier summary.',
      mode: 'deep',
    }),
    {
      onProgress: (stage) => events.push(`progress:${stage}`),
      onSources: (sources) => events.push(`sources:${sources.length}`),
      onText: (text) => events.push(`text:${text}`),
    },
  )

  expect(engine.calls[0]?.mode).toBe('deep')
  expect(engine.calls[0]?.state.turns).toEqual([{ role: 'user', content: 'Previous question' }])
  expect(engine.calls[0]?.state.summary).toBe('Earlier summary.')
  expect(events).toEqual([
    'sources:0',
    'progress:Grounding query…',
    'progress:Synthesizing answer…',
    "text:Allen's Keynotes notes ",
    'text:restlessness and thirst.',
  ])
  expect(response).toEqual({
    answer: "Allen's Keynotes notes restlessness and thirst.",
    corpusVersion: 'HomoeoLM-1',
    model: 'google/gemma-4-26b-a4b-it',
    sources: [],
  })
})

it('streams and truncates answers within the saved-chat and feedback limits without splitting surrogates', async () => {
  const engine = new StubEngine()
  engine.pieces = ['a'.repeat(11_000), 'b'.repeat(2_000), 'c']
  let streamed = ''

  const response = await new ChatService({ engine }).chat(request({ message: 'question' }), {
    onText: (piece) => {
      streamed += piece
    },
  })

  expect(streamed).toBe(`${'a'.repeat(11_000)}${'b'.repeat(1_000)}`)
  expect(response.answer).toHaveLength(MAX_GENERATED_ANSWER_CHARS)
  expect(response.answer.endsWith('…')).toBe(true)
  expect(
    SavedChatSchema.safeParse({
      title: 'Long answer',
      updatedAt: 1,
      messages: [
        { id: 0, role: 'user', content: 'question' },
        { id: 1, role: 'assistant', content: response.answer },
      ],
      history: [],
    }).success,
  ).toBe(true)
  expect(
    FeedbackSchema.safeParse({
      question: 'question',
      answer: response.answer,
      rating: 'up',
      sources: [],
    }).success,
  ).toBe(true)

  const emojiEngine = new StubEngine()
  emojiEngine.pieces = ['a'.repeat(11_999), '🌿', 'b'.repeat(20)]
  let emojiStreamed = ''
  const emojiRes = await new ChatService({ engine: emojiEngine }).chat(request({ message: 'question' }), {
    onText: (piece) => {
      emojiStreamed += piece
    },
  })
  expect(emojiRes.answer.length).toBeLessThanOrEqual(MAX_GENERATED_ANSWER_CHARS)
  expect(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])/.test(emojiRes.answer)).toBe(false)
  expect(/[\uD800-\uDBFF](?![\uDC00-\uDFFF])/.test(emojiStreamed)).toBe(false)
})

it('does not advance history when the assistant answer is blank', () => {
  expect(advanceHistory([], 'question', '   ')).toEqual([])
})

it('fails a blank answer so it cannot be billed or recorded as a completed exchange', async () => {
  const engine = new StubEngine()
  engine.pieces = ['  ', '\n']
  await expect(new ChatService({ engine }).chat(request({ message: 'Question' }))).rejects.toThrow(ProviderError)
})

it('drops confirmed symptoms and diseases sent by older Android builds', () => {
  expect(request({ message: 'A weepy woman.', symptoms: ['Mind: weeping'], diseases: ['asthma'] })).toEqual({
    message: 'A weepy woman.',
    history: [],
    mode: 'fast',
  })
})

it('rejects oversized history budgets, non-alternating history, and unknown modes', () => {
  const history = Array(5).fill({ role: 'user', content: 'x'.repeat(4_000) })
  expect(() => request({ message: 'question', history })).toThrow(/history must not exceed/)
  expect(() =>
    request({
      message: 'question',
      history: [
        { role: 'assistant', content: 'a' },
        { role: 'assistant', content: 'b' },
      ],
    }),
  ).toThrow(/alternate between user and assistant/)
  expect(() => request({ message: 'question', mode: 'invalid' })).toThrow(/mode must be/)
})

describe('compaction', () => {
  const long = (turns: number) =>
    Array.from({ length: turns }, (_, index) => ({
      role: index % 2 ? ('assistant' as const) : ('user' as const),
      content: `turn ${index}`,
    }))

  it('condenses a nearly full chat before running the engine', async () => {
    const engine = new StubEngine()
    const service = new ChatService({ engine })

    const response = await service.chat(request({ message: 'And Sepia?', history: long(16) }))

    expect(engine.compactions).toEqual([{ historyLength: 14, summary: undefined }])
    expect(engine.calls[0]?.state.summary).toBe('Earlier, the user asked about Nux vomica.')
    expect(engine.calls[0]?.state.turns).toEqual(long(16).slice(-2))
    expect(response.compacted).toEqual({
      summary: 'Earlier, the user asked about Nux vomica.',
      history: long(16).slice(-2),
    })
  })

  it('keeps the summary within one turn', async () => {
    const engine = new StubEngine()
    engine.summaryReply = 's'.repeat(5_000)

    const { summary } = await new ChatService({ engine }).compact({ history: long(4) })

    expect(summary).toHaveLength(4_000)
    expect(summary.endsWith('…')).toBe(true)
  })

  it('does not discard earlier turns or answer when compaction returns a blank summary', async () => {
    const engine = new StubEngine()
    engine.summaryReply = '  \n '
    const service = new ChatService({ engine })
    const original = request({ message: 'Next?', history: long(16), summary: 'Prior context.' })
    await expect(service.chat(original)).rejects.toThrow(ProviderError)
    expect(engine.calls).toHaveLength(0)
    expect(original.history).toEqual(long(16))

    engine.summaryReply = 'Complete summary.'
    const result = await service.chat(original)
    expect(result.compacted?.summary).toBe('Complete summary.')
    expect(engine.compactions.at(-1)).toEqual({ historyLength: 14, summary: 'Prior context.' })
  })

  it('propagates engine failures', async () => {
    const engine = new StubEngine()
    const failure = new ProviderTimeoutError('timeout')
    engine.failure = failure

    await expect(new ChatService({ engine }).chat(request({ message: 'question' }))).rejects.toBe(failure)
  })
})

describe('multi-turn session state persistence', () => {
  it('keeps cached clues separate for two accounts with identical visible exchanges', async () => {
    const engine = new StubEngine()
    const original = engine.answer.bind(engine)
    const seen: string[][] = []
    vi.spyOn(engine, 'answer').mockImplementation(async (query, state, options) => {
      seen.push([...state.accumulatedClues])
      state.accumulatedClues.push(`run ${seen.length}`)
      return original(query, state, options)
    })
    const service = new ChatService({ engine })
    const accounts = fakeAccounts()
    const app = createApp({ getService: async () => service, getAccounts: () => accounts })
    const history = advanceHistory([], 'Same question', engine.pieces.join(''))
    for (const [user, stream, followUp] of [
      ['one', true, false], ['two', false, false], ['one', false, true], ['two', true, true],
    ] as const) {
      const response = await app.request('/api/chat', {
        method: 'POST',
        headers: {
          Authorization: `Bearer token-${user}`,
          Accept: stream ? 'text/event-stream' : 'application/json',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(followUp ? { message: 'More?', history } : { message: 'Same question' }),
      })
      expect(response.status).toBe(200)
      await response.text()
    }
    // A server running without accounts can still use explicit history, but cannot
    // establish that the next request came from the same person.
    await service.chat(request({ message: 'Same question' }))
    await service.chat(request({ message: 'More?', history }))
    expect(seen).toEqual([[], [], ['run 1'], ['run 2'], [], []])
    expect(engine.calls.at(-1)?.state.turns).toEqual(history)
  })

  it('carries clues, facts, candidates, confirmed remedies, and memCache across turns without leaking failed turns', async () => {
    const seen: { clues: string[]; facts: number; candidates: number; remedies: string[]; cacheSize: number }[] = []
    let turn = 0
    const engine: HomoeoLMEngine = {
      modelName: 'google/gemma-4-26b-a4b-it',
      async answer(_query, state) {
        seen.push({
          clues: [...state.accumulatedClues],
          facts: state.knownFacts.length,
          candidates: state.candidateEntities.length,
          remedies: [...state.confirmedRemedies],
          cacheSize: state.memCache.size,
        })
        turn++
        state.accumulatedClues.push(`clue-${turn}`)
        state.knownFacts.push({ entity: 'Bryonia', book: "Allen's Keynotes", fact: `fact-${turn}` })
        state.candidateEntities = [{ name: 'Bryonia', rank: 1 }]
        state.confirmedRemedies = ['Bryonia']
        state.memCache.set(`q-${turn}`, `a-${turn}`)
        if (turn === 2) throw new ProviderTimeoutError('boom')
        return {
          queryType: 'single_symptom',
          answer: `Reply ${turn}`,
          followUpQuestions: [],
          booksCited: [],
          candidateRemedies: ['Bryonia'],
          crossBookDeductions: [],
          trace: { rounds: [], knownFacts: state.knownFacts, accumulatedClues: state.accumulatedClues },
        }
      },
      async compact() {
        return 'summary'
      },
    }
    const service = new ChatService({ engine })

    const account = { userId: 'one' }
    await service.chat(request({ message: 'Headache worse motion' }), account)
    const history1 = advanceHistory([], 'Headache worse motion', 'Reply 1')
    await expect(service.chat(request({ message: 'Retry?', history: history1 }), account)).rejects.toBeInstanceOf(ProviderTimeoutError)
    await service.chat(request({ message: 'Thirst?', history: history1 }), account)

    expect(seen).toEqual([
      { clues: [], facts: 0, candidates: 0, remedies: [], cacheSize: 0 },
      { clues: ['clue-1'], facts: 1, candidates: 1, remedies: ['Bryonia'], cacheSize: 1 },
      { clues: ['clue-1'], facts: 1, candidates: 1, remedies: ['Bryonia'], cacheSize: 1 },
    ])
  })
})
