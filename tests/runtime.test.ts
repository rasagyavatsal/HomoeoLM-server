import { mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ConfigurationError, ProviderError, ProviderTimeoutError, TokenExhaustionError } from '../src/errors.ts'
import { DEFAULT_HEALTH_TIMEOUT_MS, DEFAULT_OPENROUTER_BASE_URL, OpenAIChatClient } from '../src/llm.ts'
import type { Fetch } from '../src/http.ts'
import { buildService, loadSettings } from '../src/runtime.ts'
import { fakeFetch, json, sse, stream, timeout } from './fakes.ts'

describe('settings', () => {
  let directory: string

  beforeEach(() => {
    directory = mkdtempSync(join(tmpdir(), 'HomoeoLM-'))
  })

  afterEach(() => {
    rmSync(directory, { recursive: true, force: true })
  })

  it('defaults to HomoeoLM-1 models and reads provider keys', () => {
    const settings = loadSettings(
      {
        OPENROUTER_API_KEY: 'openrouter-key',
        MEMO_MEMORY_URL: 'https://memo.example/v1',
        MEMO_MEMORY_API_KEY: 'memory-key',
      },
      directory,
    )

    expect(settings).toEqual({
      openrouterApiKey: 'openrouter-key',
      executiveUrl: undefined,
      executiveApiKey: undefined,
      executiveModel: 'google/gemma-4-26b-a4b-it',
      memoryUrl: 'https://memo.example/v1',
      memoryApiKey: 'memory-key',
      memoryModel: 'gemma-3-1b-it',
      maxOutputTokens: 8_192,
      paraphrases: 1,
      budget: false,
      firebaseProjectId: undefined,
      firebaseApiKey: undefined,
      firebaseAuthDomain: undefined,
      webOrigins: [],
      minAndroidVersionCode: 0,
      dodoApiKey: undefined,
      dodoWebhookSecret: undefined,
      dodoProProductId: undefined,
      dodoEnvironment: 'test_mode',
      billingReturnUrl: 'https://homoeolm.com/billing',
      proPriceLabel: '₹999 / month',
    })
  })

  it('falls back to HOMOEOLM_1_* and legacy HOMEOLM_1_* variables and validates MEMO_PARAPHRASES', () => {
    const settings = loadSettings(
      {
        HOMEOLM_1_EM_MODEL: 'custom/em',
        HOMEOLM_1_MEMORY_URL: 'https://cli-memo.example/v1',
        HOMEOLM_1_MEMORY_API_KEY: 'cli-key',
        HOMEOLM_1_MEMORY_MODEL: 'cli-mem',
        MEMO_PARAPHRASES: '3',
      },
      directory,
    )
    expect(settings).toMatchObject({
      executiveModel: 'custom/em',
      memoryUrl: 'https://cli-memo.example/v1',
      memoryApiKey: 'cli-key',
      memoryModel: 'cli-mem',
      paraphrases: 3,
    })
    for (const invalid of ['0', '4', 'two', '1.5']) {
      expect(() => loadSettings({ MEMO_PARAPHRASES: invalid }, directory)).toThrow(/MEMO_PARAPHRASES/)
    }
  })

  it('prefers the environment, then .env.local, then .env', () => {
    writeFileSync(join(directory, '.env'), 'MEMO_EM_MODEL=from-env\nOPENROUTER_API_KEY=file-key\nMEMO_MEMORY_URL=\n')
    writeFileSync(join(directory, '.env.local'), 'export MEMO_EM_MODEL="from-local"\nMEMO_MAX_OUTPUT_TOKENS=1024\nMEMO_BUDGET=true\n')

    const settings = loadSettings({ OPENROUTER_API_KEY: 'env-key' }, directory)

    expect(settings.executiveModel).toBe('from-local')
    expect(settings.maxOutputTokens).toBe(1_024)
    expect(settings.budget).toBe(true)
    expect(settings.openrouterApiKey).toBe('env-key')
    expect(settings.memoryUrl).toBeUndefined()
  })

  it('reads the web origins as a comma-separated list', () => {
    const settings = loadSettings({ WEB_ORIGINS: 'https://homoeolm.com, https://homoeolm.web.app,' }, directory)

    expect(settings.webOrigins).toEqual(['https://homoeolm.com', 'https://homoeolm.web.app'])
  })

  it('reads the oldest Android build the API serves', () => {
    expect(loadSettings({ MIN_ANDROID_VERSION_CODE: '42' }, directory).minAndroidVersionCode).toBe(42)
    for (const code of ['-1', '4.2', 'latest', '9999999999']) {
      expect(() => loadSettings({ MIN_ANDROID_VERSION_CODE: code }, directory)).toThrow(/MIN_ANDROID_VERSION_CODE/)
    }
  })

  it.each(['0', '8193', 'many', '12.5'])('rejects MEMO_MAX_OUTPUT_TOKENS=%s', (value) => {
    expect(() => loadSettings({ MEMO_MAX_OUTPUT_TOKENS: value }, directory)).toThrow(ConfigurationError)
  })

  it('counts provider calls and tokens once per chat when requests overlap', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url, init) => {
      if (!init?.body) return json({ status: 'ok' })
      const executive = String(url).startsWith(DEFAULT_OPENROUTER_BASE_URL)
      if (!executive) {
        return json({ choices: [{ message: { content: 'A book excerpt' } }], usage: { prompt_tokens: 8 } })
      }
      const body = JSON.parse(String(init.body)) as { messages?: { role: string }[] }
      const hasToolReply = body.messages?.some((m) => m.role === 'tool')
      const message = hasToolReply
        ? { content: 'Sample entry' }
        : {
            content: '',
            tool_calls: [
              {
                id: 'call_1',
                type: 'function',
                function: { name: 'ask_memory', arguments: JSON.stringify({ questions: ['Index query?'] }) },
              },
            ],
          }
      return json({
        choices: [{ message, finish_reason: hasToolReply ? 'stop' : 'tool_calls' }],
        usage: { prompt_tokens: 20 },
      })
    })
    const log = vi.spyOn(console, 'info').mockImplementation(() => {})
    const service = await buildService(loadSettings({ OPENROUTER_API_KEY: 'fixture', MEMO_MEMORY_URL: 'https://memo.example/v1' }, directory))
    await Promise.all(Array.from({ length: 6 }, (_, i) =>
      service.chat({ message: `Index entry ${i}`, history: [], mode: 'fast' }),
    ))
    expect(log).toHaveBeenCalledTimes(6)
    for (const [line] of log.mock.calls) {
      expect(JSON.parse(line)).toMatchObject({
        event: 'HomoeoLM_chat',
        em: { requests: 2, promptTokens: 40, failures: 0 },
        mem: { requests: 1, promptTokens: 8, failures: 0 },
      })
    }
  })

  it('requires a valid http or https MEMO_MEMORY_URL, MEMO_EM_URL, and OPENROUTER_API_KEY when using OpenRouter', async () => {
    await expect(buildService(loadSettings({ OPENROUTER_API_KEY: 'k' }, directory))).rejects.toThrow(/MEMO_MEMORY_URL/)
    await expect(buildService(loadSettings({ MEMO_MEMORY_URL: 'ftp://invalid' }, directory))).rejects.toThrow(/http or https/)
    await expect(buildService(loadSettings({ MEMO_MEMORY_URL: 'http://' }, directory))).rejects.toThrow(/http or https/)
    await expect(buildService(loadSettings({ MEMO_MEMORY_URL: 'https://memo.example/v1' }, directory))).rejects.toThrow(
      /OPENROUTER_API_KEY/,
    )
    await expect(
      buildService(loadSettings({ MEMO_MEMORY_URL: 'https://memo.example/v1', MEMO_EM_URL: 'ftp://bad' }, directory)),
    ).rejects.toThrow(/MEMO_EM_URL/)
    expect(DEFAULT_HEALTH_TIMEOUT_MS).toBeGreaterThanOrEqual(240_000)
  })

  it('supports a self-hosted co-hosted Modal executive without OPENROUTER_API_KEY', async () => {
    const seenBodies: Record<string, unknown>[] = []
    const seenAuth: (string | null)[] = []
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      if (!init?.body) return json({ status: 'ok' })
      seenAuth.push(new Headers(init.headers).get('authorization'))
      const body = JSON.parse(String(init.body)) as Record<string, unknown>
      seenBodies.push(body)
      if (body.model === 'gemma-3-1b-it') {
        return json({ choices: [{ message: { content: 'Allen notes Bryonia worsens on motion.' } }] })
      }
      const msgs = body.messages as { role: string }[]
      const hasToolReply = msgs.some((m) => m.role === 'tool')
      return json({
        choices: [
          {
            message: hasToolReply
              ? { content: "Allen's Keynotes notes Bryonia worsens on motion." }
              : {
                  content: '',
                  tool_calls: [{ id: 'c1', type: 'function', function: { name: 'ask_memory', arguments: '{"questions":["Bryonia?"]}' } }],
                },
            finish_reason: hasToolReply ? 'stop' : 'tool_calls',
          },
        ],
      })
    })
    const service = await buildService(
      loadSettings(
        {
          MEMO_MEMORY_URL: 'https://cohosted.modal.run/v1',
          MEMO_EM_URL: 'https://cohosted.modal.run/v1',
          MEMO_MEMORY_API_KEY: 'shared-modal-key',
        },
        directory,
      ),
    )
    const res = await service.chat({ message: 'Bryonia', history: [], mode: 'fast' })
    expect(res.answer).toContain('Bryonia')
    expect(seenAuth).toEqual(['Bearer shared-modal-key', 'Bearer shared-modal-key', 'Bearer shared-modal-key'])
    // Executive calls default to the self-hosted Gemma 4 12B model and send vLLM chat_template_kwargs
    // instead of OpenRouter reasoning/provider fields.
    expect(seenBodies[0]).toMatchObject({
      model: 'google/gemma-4-12b-it',
      chat_template_kwargs: { enable_thinking: false },
    })
    expect(seenBodies[0]).not.toHaveProperty('provider')
    expect(seenBodies[0]).not.toHaveProperty('reasoning')
  })
})

describe('OpenAI chat client', () => {
  const client = (fetch: Fetch, extra: Partial<ConstructorParameters<typeof OpenAIChatClient>[0]> = {}) =>
    new OpenAIChatClient({
      baseUrl: DEFAULT_OPENROUTER_BASE_URL,
      model: 'google/gemma-4-26b-a4b-it',
      apiKey: 'openrouter-key',
      requireApiKey: true,
      label: 'OpenRouter',
      maxAttempts: 1,
      fetch,
      ...extra,
    })

  const delta = (content: string, extra: Record<string, unknown> = {}) => ({ choices: [{ delta: { content }, ...extra }] })

  it('streams a chat completion and forwards tokens', async () => {
    const fetch = fakeFetch(
      sse(
        delta('Allen notes '),
        delta('restlessness.', { finish_reason: 'stop' }),
        { choices: [], usage: { prompt_tokens: 120, completion_tokens: 30, prompt_tokens_details: { cached_tokens: 40 } } },
      ),
    )
    const pieces: string[] = []
    const llm = client(fetch)

    const answer = await llm.chatStream([{ role: 'user', content: 'Arsenicum?' }], {
      temperature: 0.3,
      maxTokens: 4_096,
      onToken: (text) => pieces.push(text),
    })

    expect(answer).toBe('Allen notes restlessness.')
    expect(pieces).toEqual(['Allen notes ', 'restlessness.'])
    expect(llm.usage.summary()).toEqual({
      requests: 1,
      failures: 0,
      promptTokens: 120,
      completionTokens: 30,
      cachedTokens: 40,
    })
    expect(fetch.calls[0]).toMatchObject({
      url: `${DEFAULT_OPENROUTER_BASE_URL}/chat/completions`,
      method: 'POST',
      headers: {
        Authorization: 'Bearer openrouter-key',
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: {
        model: 'google/gemma-4-26b-a4b-it',
        messages: [{ role: 'user', content: 'Arsenicum?' }],
        temperature: 0.3,
        max_tokens: 4_096,
        stream: true,
        stream_options: { include_usage: true },
      },
    })
  })

  it('bounds concurrent requests with maxConcurrent and records failures', async () => {
    let active = 0
    let maxActive = 0
    const fetch: Fetch = async () => {
      active++
      maxActive = Math.max(maxActive, active)
      await new Promise((resolve) => setTimeout(resolve, 15))
      active--
      return json({ choices: [{ message: { content: 'ok' } }], usage: { prompt_tokens: 10, completion_tokens: 5 } })
    }
    const llm = client(fetch, { maxConcurrent: 2 })
    const replies = await Promise.all(Array.from({ length: 5 }, () => llm.chat([{ role: 'user', content: 'q' }])))

    expect(replies).toEqual(['ok', 'ok', 'ok', 'ok', 'ok'])
    expect(maxActive).toBe(2)
    expect(llm.usage.summary()).toEqual({
      requests: 5,
      failures: 0,
      promptTokens: 50,
      completionTokens: 25,
      cachedTokens: 0,
    })
  })

  it('falls back to reading a JSON completion when a server ignores stream=true', async () => {
    const fetch = fakeFetch(json({ choices: [{ message: { content: 'Plain JSON reply.' } }] }))
    const pieces: string[] = []

    const text = await client(fetch).chatStream([{ role: 'user', content: 'Hi' }], {
      onToken: (chunk) => pieces.push(chunk),
    })

    expect(text).toBe('Plain JSON reply.')
    expect(pieces).toEqual(['Plain JSON reply.'])
  })

  it.each(['', 'Partial answer'])(
    'rejects length-limited streaming responses (%j)',
    async (content) => {
      const fetch = fakeFetch(sse(delta(content, { finish_reason: 'length' })))

      await expect(client(fetch).chatStream([{ role: 'user', content: 'prompt' }])).rejects.toThrow(TokenExhaustionError)
    },
  )

  it('reads events split across chunks and CRLF line endings', async () => {
    const fetch = fakeFetch(stream('data: {"choices":[{"delta":{"con', 'tent":"Split."}}]}\r\n\r\n', 'data: [DONE]\r\n'))

    expect(await client(fetch).chatStream([{ role: 'user', content: 'prompt' }])).toBe('Split.')
  })

  it('accepts a final stop reason even without a separate DONE marker', async () => {
    const fetch = fakeFetch(stream('data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n'))
    expect(await client(fetch).chatStream([])).toBe('OK')
  })

  it.each([
    stream('data: {"choices":[{"delta":{"content":"Partial"}}]}\n\n'),
    sse(delta('Partial'), delta('', { finish_reason: 'error' })),
    sse(delta('Partial'), delta('', { finish_reason: 'content_filter' })),
    sse(delta('Partial'), { choices: [{ delta: { content: 123 } }] }),
  ])('fails an incomplete stream without replaying already displayed tokens', async (response) => {
    const fetch = fakeFetch(response, sse(delta('replay')))
    const llm = client(fetch, { maxAttempts: 2 })
    const pieces: string[] = []
    await expect(llm.chatStream([], { onToken: (text) => pieces.push(text) })).rejects.toThrow(ProviderError)
    expect(pieces).toEqual(['Partial'])
    expect(fetch.calls).toHaveLength(1)
    expect(llm.usage.summary()).toMatchObject({ requests: 0, failures: 1 })
  })

  it.each([
    ['length', TokenExhaustionError],
    ['error', ProviderError],
  ] as const)('rejects a JSON fallback ending in %s before displaying it', async (reason, error) => {
    const fetch = fakeFetch(json({ choices: [{ message: { content: 'Partial' }, finish_reason: reason }] }))
    const pieces: string[] = []
    const llm = client(fetch)
    await expect(llm.chatStream([], { onToken: (text) => pieces.push(text) })).rejects.toThrow(error)
    expect(pieces).toEqual([])
    expect(llm.usage.summary()).toMatchObject({ requests: 0, failures: 1 })
  })

  it.each([
    sse({ choices: [] }),
    sse({ error: { message: 'provider secret' } }),
    sse(delta('Half'), { error: { message: 'provider secret' }, choices: [{ delta: { content: '' }, finish_reason: 'error' }] }),
    sse({ choices: 'none' }),
    sse(delta('  ')),
    stream('data: not json\n\n'),
    new Response(null, { status: 200 }),
  ])('rejects unusable streaming responses', async (response) => {
    await expect(client(fakeFetch(response)).chatStream([{ role: 'user', content: 'prompt' }])).rejects.toThrow(ProviderError)
  })

  it.each([
    ['length', TokenExhaustionError],
    ['error', ProviderError],
    ['content_filter', ProviderError],
  ] as const)('rejects unfinished non-streamed completions ending in %s', async (reason, error) => {
    const llm = client(fakeFetch(json({ choices: [{ message: { content: 'Partial summary' }, finish_reason: reason }] })))
    await expect(llm.chat([])).rejects.toThrow(error)
    expect(llm.usage.summary()).toMatchObject({ requests: 0, failures: 1 })
  })

  it('still allows an explicitly capped memory excerpt without sending the option to the provider', async () => {
    const fetch = fakeFetch(json({ choices: [{ message: { content: 'Excerpt' }, finish_reason: 'length' }] }))
    expect(await client(fetch).chat([], { allowTruncated: true })).toBe('Excerpt')
    expect(fetch.calls[0]?.body).not.toHaveProperty('allowTruncated')
  })

  it('repairs invalid JSON once via chatJson', async () => {
    const fetch = fakeFetch(
      json({ choices: [{ message: { content: 'Here you go, not json.' } }] }),
      json({ choices: [{ message: { content: '```json\n{"ok": true}\n```' } }] }),
    )

    expect(await client(fetch).chatJson([{ role: 'user', content: 'Return json' }])).toEqual({ ok: true })
    expect(fetch.calls).toHaveLength(2)
    expect(fetch.calls[1]?.body).toMatchObject({ temperature: 0 })
  })

  it('classifies timeouts without exposing details', async () => {
    const error = await client(fakeFetch(timeout()))
      .chat([{ role: 'user', content: 'prompt' }])
      .catch((err: unknown) => err)

    expect(error).toBeInstanceOf(ProviderTimeoutError)
    expect(String(error)).toMatch(/timed out/)
    expect(String(error)).not.toContain('timeout secret')
  })

  it('does not include provider response bodies in errors', async () => {
    const error = await client(fakeFetch(new Response('provider secret response', { status: 502 })))
      .chat([{ role: 'user', content: 'prompt' }])
      .catch((err: unknown) => err)

    expect(error).toBeInstanceOf(ProviderError)
    expect(String(error)).toMatch(/status 502/)
    expect(String(error)).not.toContain('provider secret response')
  })

  it.each(['chat', 'chatStream'] as const)('counts a terminal HTTP failure once for %s', async (method) => {
    const llm = client(fakeFetch(new Response('unavailable', { status: 503 })))
    await expect(llm[method]([{ role: 'user', content: 'prompt' }])).rejects.toThrow('status 503')
    expect(llm.usage.failures).toBe(1)
  })

  it.each([400, 401, 403, 404])('fails immediately without retrying HTTP %s', async (status) => {
    const chatFetch = fakeFetch(new Response('bad', { status }))
    await expect(client(chatFetch, { maxAttempts: 3 }).chat([{ role: 'user', content: 'prompt' }])).rejects.toThrow(
      `status ${status}`,
    )
    expect(chatFetch.calls).toHaveLength(1)

    const streamFetch = fakeFetch(new Response('bad', { status }))
    await expect(client(streamFetch, { maxAttempts: 3 }).chatStream([{ role: 'user', content: 'prompt' }])).rejects.toThrow(
      `status ${status}`,
    )
    expect(streamFetch.calls).toHaveLength(1)
  })

  it('aborts promptly without converting client abort to ProviderError', async () => {
    const controller = new AbortController()
    const fetch: Fetch = (_url, init) =>
      new Promise((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))
      })
    setTimeout(() => controller.abort(), 15)

    const error = await client(fetch, { maxAttempts: 3 })
      .chat([{ role: 'user', content: 'prompt' }], { signal: controller.signal })
      .catch((err: unknown) => err)

    expect(error).toBeInstanceOf(Error)
    expect((error as Error).name).toBe('AbortError')
  })

  const trickle = (chunks: string[], everyMs: number, close = true): Fetch => async (_url, init) => {
    const signal = init!.signal!
    const encoder = new TextEncoder()
    let timer: ReturnType<typeof setInterval> | undefined
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        signal.addEventListener('abort', () => (clearInterval(timer), controller.error(signal.reason)))
        timer = setInterval(() => {
          const chunk = chunks.shift()
          if (chunk !== undefined) return controller.enqueue(encoder.encode(chunk))
          clearInterval(timer)
          if (close) controller.close()
        }, everyMs)
      },
      cancel: () => clearInterval(timer),
    })
    return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
  }
  const event = (content: string) => `data: ${JSON.stringify(delta(content))}\n\n`

  it('streams a long answer past the idle limit while SSE comments arrive', async () => {
    const fetch = trickle([': OPENROUTER PROCESSING\n\n', ': OPENROUTER PROCESSING\n\n', event('Long '), event('answer.'), 'data: [DONE]\n\n'], 20)

    expect(
      await client(fetch, { streamTimeoutMs: 1_000, idleTimeoutMs: 50 }).chatStream([{ role: 'user', content: 'prompt' }]),
    ).toBe('Long answer.')
  })

  it.each([
    ['nothing arrives for the idle limit', 1_000, 30, false],
    ['the answer takes longer than the whole limit', 60, 1_000, true],
  ])('times out when %s', async (_, streamTimeoutMs, idleTimeoutMs, steady) => {
    const keepAlive = Array.from({ length: 100 }, () => ': OPENROUTER PROCESSING\n\n')
    const fetch = trickle(steady ? keepAlive : [event('Half')], 10, false)

    await expect(
      client(fetch, { streamTimeoutMs, idleTimeoutMs }).chatStream([{ role: 'user', content: 'prompt' }]),
    ).rejects.toBeInstanceOf(ProviderTimeoutError)
  })

  it('streams tool_calls incrementally without leaking leading whitespace and falls back cleanly on JSON responses', async () => {
    const fetch = fakeFetch(
      sse(
        { choices: [{ delta: { content: ' \n' } }] },
        {
          choices: [
            {
              delta: {
                tool_calls: [
                  { index: 0, id: 'call_abc', type: 'function', function: { name: 'ask_memory', arguments: '{"questions":[' } },
                ],
              },
            },
          ],
        },
        {
          choices: [
            {
              delta: {
                tool_calls: [{ index: 0, function: { arguments: '"Bryonia?"]}' } }],
              },
              finish_reason: 'tool_calls',
            },
          ],
        },
      ),
      json({
        choices: [
          {
            message: {
              content: '',
              tool_calls: [{ id: 'call_json', type: 'function', function: { name: 'ask_memory', arguments: '{"questions":["Q?"]}' } }],
            },
            finish_reason: 'tool_calls',
          },
        ],
      }),
    )
    const llm = client(fetch)
    const emitted: string[] = []

    const streamed = await llm.chatTurnStream([{ role: 'user', content: 'Bryonia' }], {
      onToken: (chunk) => emitted.push(chunk),
    })
    expect(emitted).toEqual([])
    expect(streamed).toEqual({
      content: ' \n',
      toolCalls: [{ id: 'call_abc', type: 'function', function: { name: 'ask_memory', arguments: '{"questions":["Bryonia?"]}' } }],
      finishReason: 'tool_calls',
    })

    const jsonFallback = await llm.chatTurnStream([{ role: 'user', content: 'Q' }], {
      onToken: (chunk) => emitted.push(chunk),
    })
    expect(emitted).toEqual([])
    expect(jsonFallback.toolCalls).toEqual([
      { id: 'call_json', type: 'function', function: { name: 'ask_memory', arguments: '{"questions":["Q?"]}' } },
    ])
  })

  it('rejects length-truncated and empty tool turns', async () => {
    const lenClient = client(fakeFetch(json({ choices: [{ message: { content: 'cut' }, finish_reason: 'length' }] })))
    await expect(lenClient.chatTurn([{ role: 'user', content: 'hi' }])).rejects.toThrow(TokenExhaustionError)

    const emptyClient = client(fakeFetch(json({ choices: [{ message: { content: '  ' }, finish_reason: 'stop' }] })))
    await expect(emptyClient.chatTurn([{ role: 'user', content: 'hi' }])).rejects.toThrow(ProviderError)
  })
})
