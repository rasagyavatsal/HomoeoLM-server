import { describe, expect, it } from 'vitest'

import { BOOKS, detectBooksCited, extractRemediesFromText } from '../src/books.ts'
import {
  ASK_MEMORY_TOOL,
  MemoExecutiveEngine,
  buildExecutiveSystemPrompt,
  buildOpenRouterExtraBody,
  classifyQuery,
  compactionPrompt,
  computeCandidateIdkStreaks,
  computeDeadEnds,
  createSessionState,
  extractFollowUpQuestions,
  extractLeadingRemedies,
  isIdk,
  parseStreamedSynthesis,
  pickBestCandidates,
} from '../src/HomoeoLM.ts'
import {
  extractJson,
  type ChatCallOptions,
  type ChatMessage,
  type ChatTurnResult,
  type ModelClient,
  type StreamCallOptions,
  type ToolCall,
} from '../src/llm.ts'

function askMemoryCall(questions: string[], id = 'call_1'): ToolCall {
  return {
    id,
    type: 'function',
    function: {
      name: 'ask_memory',
      arguments: JSON.stringify({ questions }),
    },
  }
}

class ScriptedModel implements ModelClient {
  readonly model: string
  readonly calls: { messages: ChatMessage[]; options: ChatCallOptions | undefined }[] = []
  readonly #turns: ChatTurnResult[]
  readonly #textQueue: string[]

  constructor(model: string, { turns = [], text = [] }: { turns?: ChatTurnResult[]; text?: string[] }) {
    this.model = model
    this.#turns = [...turns]
    this.#textQueue = [...text]
  }

  async chat(messages: readonly ChatMessage[], options?: ChatCallOptions): Promise<string> {
    this.calls.push({ messages: [...messages], options })
    const next = this.#textQueue.shift()
    if (next === undefined) throw new Error(`unexpected chat call on ${this.model}`)
    return next
  }

  async chatJson(messages: readonly ChatMessage[], options?: ChatCallOptions): Promise<unknown> {
    return extractJson(await this.chat(messages, options))
  }

  async chatTurn(messages: readonly ChatMessage[], options?: ChatCallOptions): Promise<ChatTurnResult> {
    this.calls.push({ messages: [...messages], options })
    const next = this.#turns.shift()
    if (next === undefined) throw new Error(`unexpected chatTurn call on ${this.model}`)
    return next
  }

  async chatTurnStream(messages: readonly ChatMessage[], options?: StreamCallOptions): Promise<ChatTurnResult> {
    const turn = await this.chatTurn(messages, options)
    if (!turn.toolCalls.length && turn.content) {
      options?.onToken?.(turn.content)
    }
    return turn
  }
}

describe('books and text helpers', () => {
  it('lists the five classical HomoeoLM-1 texts', () => {
    expect(BOOKS.map((book) => book.bookId)).toEqual([
      'allen_keynotes',
      'boenninghausen_tpb',
      'boericke_mm',
      'boger_synoptic',
      'kent_repertory',
    ])
  })

  it('detects cited books and canonical remedy names', () => {
    expect(detectBooksCited("Kent's Repertory and Allen's Keynotes agree.")).toEqual([
      "Allen's Keynotes and Characteristics",
      "Kent's Repertory of the Homoeopathic Materia Medica",
    ])
    expect(extractRemediesFromText('Compare Arsenicum album with Pulsatilla nigricans and arsenicum album.')).toEqual([
      'Arsenicum album',
      'Pulsatilla nigricans',
    ])
    expect(detectBooksCited('A challenging, fallen case from Kentucky with generic keynotes and repertory rubrics.')).toEqual([])
    expect(detectBooksCited("Boenninghausen's repertory lists this.")).toEqual(["Boenninghausen's Therapeutic Pocket Book"])
    expect(extractRemediesFromText('Bryónia alba and Rhus-toxicodendron')).toEqual(['Bryonia alba', 'Rhus toxicodendron'])
    expect(extractRemediesFromText('Compare Bryonia, Calc carb, and Rhus tox.')).toEqual([
      'Bryonia alba',
      'Calcarea carbonica',
      'Rhus toxicodendron',
    ])
    expect(extractRemediesFromText('Tell me about Calcarea phosphorica')).toEqual(['Calcarea phosphorica'])
  })

  it('parses fenced and prose-wrapped JSON', () => {
    expect(extractJson('```json\n{"a": 1}\n```')).toEqual({ a: 1 })
    expect(extractJson('Result: {"b": [2, 3]} done')).toEqual({ b: [2, 3] })
    expect(extractJson('Note {x}: {"answer": "ok"}')).toEqual({ answer: 'ok' })
    expect(extractJson('{"answer": "ok"} trailing {note}')).toEqual({ answer: 'ok' })
    expect(() => extractJson('not json at all')).toThrow()
  })

  it('classifies queries and extracts follow-ups and leading remedies', () => {
    expect(classifyQuery('Arsenicum album', createSessionState())).toBe('remedy_query')
    expect(classifyQuery('Petroleum', createSessionState())).toBe('remedy_query')
    expect(classifyQuery('Tell me about Petroleum', createSessionState())).toBe('remedy_query')
    expect(classifyQuery('He spilled petroleum on his hands and got itching', createSessionState())).toBe('couple_symptoms')
    expect(classifyQuery('Spilled borax in the kitchen', createSessionState())).toBe('single_symptom')
    expect(classifyQuery('thirst', createSessionState())).toBe('single_symptom')
    expect(classifyQuery('thirst, chill, and restlessness', createSessionState())).toBe('couple_symptoms')
    expect(classifyQuery('more details', createSessionState([{ role: 'user', content: 'hi' }]))).toBe('followup_reply')

    const parsed = parseStreamedSynthesis(
      "Summary prose.\n\n## Cross-Book Deductions\n- Books agree\n\n## Follow-Up Questions\n- Is the patient chilly?",
    )
    expect(parsed).toEqual({
      answer: 'Summary prose.',
      deductions: ['Books agree'],
      followUps: ['Is the patient chilly?'],
    })

    const withMidHeading = parseStreamedSynthesis(
      'Intro.\n\n## Cross-Book Deductions\n- Point A\n\n## Differential\nKeep this section.\n\n```md\n## Follow-Up Questions\n- Ignored\n```',
    )
    expect(withMidHeading).toEqual({
      answer: 'Intro.\n\n## Differential\nKeep this section.\n\n```md\n## Follow-Up Questions\n- Ignored\n```',
      deductions: ['Point A'],
      followUps: [],
    })

    expect(
      extractFollowUpQuestions('Summary prose.\n\n1. Is the pain better from warmth?\n2. Does it worsen after midnight?'),
    ).toEqual(['Is the pain better from warmth?', 'Does it worsen after midnight?'])

    expect(
      extractLeadingRemedies(
        'Broad list: Aconitum napellus, Belladonna, Calcarea carbonica, Chamomilla.\n\n### Leading Remedy: Pulsatilla\n\n**Bryonia** is secondary.',
      ).slice(0, 2),
    ).toEqual(['Pulsatilla nigricans', 'Bryonia alba'])
  })

  it('computes dead ends, IDK streaks, and top candidates', () => {
    const history = [
      {
        round: 0,
        phase: 'entity_pinning' as const,
        sub_questions_raw: [{ question: 'q1', targets_candidate: 'Bryonia' }],
        mem_responses: [{ question: 'q1', answer: "I don't know." }],
      },
      {
        round: 1,
        phase: 'entity_pinning' as const,
        sub_questions_raw: [{ question: 'q1', targets_candidate: 'Bryonia' }],
        mem_responses: [{ question: 'q1', answer: 'I do not know.' }],
      },
    ]
    expect(isIdk("I don't know.")).toBe(true)
    expect(computeDeadEnds(history, 2)).toEqual(['q1'])
    expect(computeCandidateIdkStreaks(history).get('Bryonia')).toBe(2)
    expect(
      pickBestCandidates([
        { name: 'Sepia', rank: 2 },
        { name: 'Bryonia', rank: 1 },
        { name: 'Arsenicum album', rank: 1 },
      ]),
    ).toEqual({
      primary: 'Bryonia',
      top: ['Bryonia', 'Arsenicum album', 'Sepia'],
      ambiguous: true,
    })
  })

  it('routes OpenRouter for latency by default and price in budget mode', () => {
    expect(buildOpenRouterExtraBody('google/gemma-4-26b-a4b-it')).toEqual({
      reasoning: { effort: 'none' },
      provider: { sort: 'latency', allow_fallbacks: true },
    })
    expect(buildOpenRouterExtraBody('google/gemma-4-26b-a4b-it', { budget: true })).toMatchObject({
      reasoning: { effort: 'none' },
      provider: { max_price: { prompt: 0.08, completion: 0.27 } },
    })
  })

  it('builds a clean system prompt with compacted summary and no clinical/practitioner phrasing', () => {
    const prompt = buildExecutiveSystemPrompt('Earlier case about Arsenicum.', { mode: 'fast' })
    expect(prompt).toContain('<summary>Earlier case about Arsenicum.</summary>')
    expect(prompt).toContain('ask_memory')
    expect(prompt).toContain('blank line after every heading')
    expect(prompt).toContain('NEVER emit horizontal rules')
    expect(prompt).toContain('historical homoeopathic materia medica and repertory reference assistant')
    expect(prompt).not.toMatch(/\bpractitioner\b/i)
    expect(prompt).not.toMatch(/\bclinical(?:ly)?\b/i)
  })
})

describe('MemoExecutiveEngine', () => {
  it('runs the native ask_memory tool loop, caches MEM questions, and streams synthesis', async () => {
    const em = new ScriptedModel('google/gemma-4-26b-a4b-it', {
      turns: [
        {
          content: '',
          toolCalls: [askMemoryCall(["What does Allen's Keynotes say about Arsenicum album?"], 'call_1')],
          finishReason: 'tool_calls',
        },
        {
          content: '',
          toolCalls: [
            askMemoryCall(
              [
                "What does Allen's Keynotes say about Arsenicum album?",
                "What does Kent's Repertory record for midnight restlessness?",
              ],
              'call_2',
            ),
          ],
          finishReason: 'tool_calls',
        },
        {
          content: "Allen's Keynotes and Kent's Repertory both highlight midnight restlessness for **Arsenicum album**.",
          toolCalls: [],
          finishReason: 'stop',
        },
      ],
    })
    const mem = new ScriptedModel('gemma-3-1b-it', {
      text: [
        'Allen notes great anguish and restlessness worse after midnight.',
        "Kent's Repertory lists Arsenicum album in grade 3 for restlessness after midnight.",
      ],
    })
    const progress: string[] = []
    const tokens: string[] = []
    let warmed = 0

    const result = await new MemoExecutiveEngine(em, mem, { warmup: async () => (++warmed, true) }).answer(
      'Arsenicum album midnight restlessness',
      createSessionState(),
      {
        mode: 'fast',
        onProgress: (stage) => progress.push(stage),
        onToken: (token) => tokens.push(token),
      },
    )

    expect(warmed).toBe(1)
    expect(mem.calls).toHaveLength(2) // duplicate question served from memCache
    expect(em.calls[0]?.options?.tools).toEqual([ASK_MEMORY_TOOL])
    expect(em.calls[0]?.options?.toolChoice).toEqual({ type: 'function', function: { name: 'ask_memory' } })
    expect(em.calls[1]?.options?.toolChoice).toBe('auto')
    expect(em.calls[2]?.options?.tools).toBeUndefined()
    expect(progress).toEqual([
      'Grounding query…',
      'Consulting classical books…',
      'Refining differential & books…',
      'Cross-checking books…',
      'Synthesizing answer…',
    ])
    expect(tokens.join('')).toBe(result.answer)
    expect(result.booksCited).toEqual([
      "Allen's Keynotes and Characteristics",
      "Kent's Repertory of the Homoeopathic Materia Medica",
    ])
    expect(result.candidateRemedies[0]).toBe('Arsenicum album')
    expect(result.trace.rounds).toHaveLength(2)
  })

  it('finishes in 2 EM calls when Turn 2 answers directly and preserves streamed markdown sections', async () => {
    const streamedMarkdown =
      "Bryonia is worse from motion in Allen's Keynotes and Boericke's Materia Medica.\n\n## Cross-Book Deductions\n- Allen and Boericke agree.\n\n## Follow-Up Questions\n- Is there great thirst for cold water?"
    const em = new ScriptedModel('google/gemma-4-26b-a4b-it', {
      turns: [
        { content: '', toolCalls: [askMemoryCall(['Which remedies worsen from motion?'])], finishReason: 'tool_calls' },
        { content: streamedMarkdown, toolCalls: [], finishReason: 'stop' },
      ],
    })
    const mem = new ScriptedModel('gemma-3-1b-it', { text: ['Allen and Boericke both emphasize Bryonia alba worse from motion.'] })
    const progress: string[] = []
    const tokens: string[] = []

    const result = await new MemoExecutiveEngine(em, mem).answer('motion', createSessionState(), {
      mode: 'fast',
      onProgress: (stage) => progress.push(stage),
      onToken: (chunk) => tokens.push(chunk),
    })

    expect(em.calls).toHaveLength(2)
    expect(tokens.join('')).toBe(streamedMarkdown)
    expect(result.answer).toBe(streamedMarkdown)
    expect(result.crossBookDeductions).toEqual(['Allen and Boericke agree.'])
    expect(result.followUpQuestions).toEqual(['Is there great thirst for cold water?'])
    expect(progress).toEqual([
      'Grounding query…',
      'Consulting classical books…',
      'Refining differential & books…',
      'Synthesizing answer…',
    ])
  })

  it('disables further tool rounds in fast mode when Round 1 returns only IDKs', async () => {
    const em = new ScriptedModel('google/gemma-4-26b-a4b-it', {
      turns: [
        { content: '', toolCalls: [askMemoryCall(["Does Kent's Repertory mention serum troponin-I?"])], finishReason: 'tool_calls' },
        { content: 'The historical books do not record modern laboratory cutoffs.', toolCalls: [], finishReason: 'stop' },
      ],
    })
    const mem = new ScriptedModel('gemma-3-1b-it', { text: ["I don't know."] })

    const result = await new MemoExecutiveEngine(em, mem).answer('Modern troponin cutoff', createSessionState(), {
      mode: 'fast',
      onToken: () => {},
    })

    expect(em.calls).toHaveLength(2)
    expect(em.calls[1]?.options?.tools).toBeUndefined()
    expect(result.trace.rounds).toHaveLength(1)
    expect(result.answer).toContain('do not record')
  })

  it('allows up to 4 tool rounds in deep mode and falls back to grounding if Turn 1 ignores tool_choice', async () => {
    const em = new ScriptedModel('google/gemma-4-26b-a4b-it', {
      turns: [
        { content: '', toolCalls: [askMemoryCall(['Round 1 Q'])], finishReason: 'tool_calls' },
        { content: '', toolCalls: [askMemoryCall(['Round 2 Q'], 'call_2')], finishReason: 'tool_calls' },
        { content: '', toolCalls: [askMemoryCall(['Round 3 Q'], 'call_3')], finishReason: 'tool_calls' },
        { content: "Allen's Keynotes and Boericke's Materia Medica point to **Nux vomica**.", toolCalls: [], finishReason: 'stop' },
      ],
    })
    const mem = new ScriptedModel('gemma-3-1b-it', {
      text: ['Nux vomica is irritable.', 'Wakes at 3 a.m.', 'Boericke confirms oversensitivity.'],
    })
    const progress: string[] = []

    const deepResult = await new MemoExecutiveEngine(em, mem).answer('Irritable chilly patient', createSessionState(), {
      mode: 'deep',
      onProgress: (stage) => progress.push(stage),
      onToken: () => {},
    })

    expect(deepResult.trace.rounds).toHaveLength(3)
    expect(deepResult.candidateRemedies[0]).toBe('Nux vomica')
    expect(progress).toContain('Cross-checking books (round 3)…')

    // Fallback when Turn 1 returns text instead of calling ask_memory:
    const ungroundedEm = new ScriptedModel('google/gemma-4-26b-a4b-it', {
      turns: [
        { content: 'Ungrounded guess that must be discarded.', toolCalls: [], finishReason: 'stop' },
        { content: "Grounded in Allen's Keynotes: **Bryonia** worsens from motion.", toolCalls: [], finishReason: 'stop' },
      ],
    })
    const fallbackMem = new ScriptedModel('gemma-3-1b-it', { text: ["Allen's Keynotes: Bryonia is worse from motion."] })
    const streamed: string[] = []

    const fallbackRes = await new MemoExecutiveEngine(ungroundedEm, fallbackMem).answer('worse from motion', createSessionState(), {
      mode: 'fast',
      onToken: (chunk) => streamed.push(chunk),
    })

    expect(fallbackMem.calls).toHaveLength(1)
    expect(fallbackRes.answer).toContain('Bryonia')
    expect(streamed.join('')).toBe(fallbackRes.answer)
  })

  it('aborts promptly while waiting for warmup and skips repeat warmup inside TTL', async () => {
    let warmCalls = 0
    const em = new ScriptedModel('google/gemma-4-26b-a4b-it', {
      turns: [
        { content: '', toolCalls: [askMemoryCall(['q1'])], finishReason: 'tool_calls' },
        { content: 'First.', toolCalls: [], finishReason: 'stop' },
        { content: '', toolCalls: [askMemoryCall(['q2'])], finishReason: 'tool_calls' },
        { content: 'Second.', toolCalls: [], finishReason: 'stop' },
      ],
    })
    const mem = new ScriptedModel('gemma-3-1b-it', { text: ["I don't know.", "I don't know."] })
    const engine = new MemoExecutiveEngine(em, mem, {
      warmup: async () => {
        warmCalls++
        return true
      },
      warmupTtlMs: 60_000,
    })

    await engine.answer('first', createSessionState(), { mode: 'fast', onToken: () => {} })
    await engine.answer('second', createSessionState(), { mode: 'fast', onToken: () => {} })
    expect(warmCalls).toBe(1)

    const controller = new AbortController()
    const slowEngine = new MemoExecutiveEngine(
      new ScriptedModel('google/gemma-4-26b-a4b-it', {
        turns: [{ content: '', toolCalls: [askMemoryCall(['q'])], finishReason: 'tool_calls' }],
      }),
      new ScriptedModel('gemma-3-1b-it', { text: [] }),
      {
        warmup: () => new Promise<boolean>(() => {}),
      },
    )
    const started = Date.now()
    setTimeout(() => controller.abort(), 20)
    await expect(
      slowEngine.answer('cough', createSessionState(), { mode: 'fast', signal: controller.signal }),
    ).rejects.toMatchObject({ name: 'AbortError' })
    expect(Date.now() - started).toBeLessThan(1_000)
  })

  it('caps MEM batch fan-out to 6, skips caching blank MEM replies, handles unknown tools, and rejects empty answers', async () => {
    const manyQs = Array.from({ length: 20 }, (_, i) => `Q${i}?`)
    const em = new ScriptedModel('google/gemma-4-26b-a4b-it', {
      turns: [
        {
          content: '',
          toolCalls: [
            { id: 'call_bad', type: 'function', function: { name: 'other_tool', arguments: '{}' } },
            askMemoryCall(manyQs, 'call_ok'),
          ],
          finishReason: 'tool_calls',
        },
        { content: '   ', toolCalls: [], finishReason: 'stop' },
      ],
    })
    const mem = new ScriptedModel('gemma-3-1b-it', { text: Array(6).fill('   ') })
    const state = createSessionState()

    await expect(new MemoExecutiveEngine(em, mem).answer('cough', state, { mode: 'fast' })).rejects.toThrow(/empty response/)
    expect(mem.calls).toHaveLength(6)
    expect(state.memCache.size).toBe(0)
    // Verify both tool_call_ids received matching role: "tool" replies.
    const toolReplies = em.calls[1]?.messages.filter((m) => m.role === 'tool') ?? []
    expect(toolReplies.map((m) => m.tool_call_id)).toEqual(['call_bad', 'call_ok'])
  })

  it('preserves summary when compactionPrompt drops older turns to fit maxChars', () => {
    const prompt = compactionPrompt(
      {
        history: [
          { role: 'user', content: 'A'.repeat(400) },
          { role: 'assistant', content: 'B'.repeat(400) },
          { role: 'user', content: 'LATEST_Q' },
        ],
        summary: 'KEEP_SUMMARY',
      },
      300,
    )
    expect(prompt).toContain('<summary>KEEP_SUMMARY</summary>')
    expect(prompt).toContain('LATEST_Q')
    expect(prompt).not.toContain('AAAA')
  })

  it('coalesces concurrent warm() calls and keeps warmup alive if one caller aborts', async () => {
    let calls = 0
    let resolveWarm!: (value: boolean) => void
    const engine = new MemoExecutiveEngine(
      { model: 'em', chat: async () => '', chatJson: async () => ({}) },
      { model: 'mem', chat: async () => '', chatJson: async () => ({}) },
      {
        warmup: () => {
          calls++
          return new Promise<boolean>((resolve) => {
            resolveWarm = resolve
          })
        },
        warmupTtlMs: 60_000,
      },
    )
    const controller = new AbortController()
    const first = engine.warm(controller.signal)
    const second = engine.warm()
    controller.abort()

    await expect(first).rejects.toMatchObject({ name: 'AbortError' })
    resolveWarm(true)
    expect(await second).toBe(true)
    expect(await engine.warm()).toBe(true)
    expect(calls).toBe(1)
  })

  it('extracts remedies in text appearance order including common short names and abbreviations', () => {
    expect(
      extractRemediesFromText('Sulphur, Pulsatilla, Sepia, Thuja, Apis, Lycopodium, Phosphorus, Nux vomica, Bryonia alba.'),
    ).toEqual([
      'Sulphur',
      'Pulsatilla nigricans',
      'Sepia officinalis',
      'Thuja occidentalis',
      'Apis mellifica',
      'Lycopodium clavatum',
      'Phosphorus',
      'Nux vomica',
      'Bryonia alba',
    ])
    expect(extractRemediesFromText('Compare Am-m., Nat-m., and Calc-c. with Rhus-t.')).toEqual([
      'Ammonium muriaticum',
      'Natrum muriaticum',
      'Calcarea carbonica',
      'Rhus toxicodendron',
    ])
    expect(classifyQuery('Tell me about Sepia and Thuja', createSessionState())).toBe('remedy_query')
  })
})
