/**
 * The API as the end-to-end tests drive it, with accounts in the Firebase emulators.
 * Answers are scripted unless the caller explicitly requests live providers.
 */

import { setTimeout as sleep } from 'node:timers/promises'

import { serve } from '@hono/node-server'

import { firebaseAccounts } from '../src/accounts.ts'
import { type ChatHandler, createApp, productionDependencies } from '../src/app.ts'
import { type DodoEnvironment, firestoreBillingService } from '../src/billing.ts'
import {
  type ChatOptions,
  type ChatRequest,
  type ChatResponse,
  type CompactRequest,
  type CompactResponse,
  PRO_PRICE_LABEL,
} from '../src/contracts.ts'
import { shouldCompact } from '../src/conversation.ts'
import { ProviderTimeoutError } from '../src/errors.ts'
import { RateLimiter } from '../src/rate-limit.ts'
import {
  API_KEY,
  AUTH_EMULATOR,
  CHAT_LIMIT,
  E2E_PORT,
  FAIL_ONCE,
  FIRESTORE_EMULATOR,
  PROJECT_ID,
  SLOW,
  SOURCES,
  SUMMARY_PREFIX,
  WEB_E2E_URL,
  answerTo,
} from './scenario.ts'

// firebase-admin reads these to talk to the emulators instead of Google.
const live = process.argv.includes('--live-models')
process.env.FIREBASE_AUTH_EMULATOR_HOST = live ? AUTH_EMULATOR : process.env.FIREBASE_AUTH_EMULATOR_HOST ?? AUTH_EMULATOR
process.env.FIRESTORE_EMULATOR_HOST = live ? FIRESTORE_EMULATOR : process.env.FIRESTORE_EMULATOR_HOST ?? FIRESTORE_EMULATOR

/** Answers from `scenario.ts`, streamed a word at a time like the providers'. */
class ScriptedChat implements ChatHandler {
  readonly #failed = new Set<string>()

  async chat(request: ChatRequest, { onProgress, onSources, onText, signal }: ChatOptions = {}): Promise<ChatResponse> {
    const { message, history, mode } = request
    const compacted = shouldCompact(request) ? await this.compact(request, { signal }) : undefined
    onProgress?.('Grounding query…')
    await sleep(50, undefined, { signal })
    if (message.includes(FAIL_ONCE) && !this.#failed.has(message)) {
      this.#failed.add(message)
      throw new ProviderTimeoutError('scripted timeout')
    }
    onProgress?.(mode === 'deep' ? 'Narrowing differential…' : 'Refining differential & books…')
    onSources?.(SOURCES)
    onProgress?.('Synthesizing answer…')
    const answer = answerTo(message, history.findLast((turn) => turn.role === 'user')?.content, mode)
    const delay = message.includes(SLOW) ? 100 : 5
    for (const word of answer.split(/(?<= )/)) {
      await sleep(delay, undefined, { signal })
      onText?.(word)
    }
    return { answer, corpusVersion: 'HomoeoLM-1', model: 'scripted', sources: SOURCES, ...(compacted && { compacted }) }
  }

  async compact({ history, summary }: CompactRequest, { signal }: { signal?: AbortSignal } = {}): Promise<CompactResponse> {
    await sleep(50, undefined, { signal })
    const questions = history.slice(0, -2).filter((turn) => turn.role === 'user')
    const added = `${SUMMARY_PREFIX} ${questions.map((turn) => turn.content).join(' ')}`.trim()
    return { summary: summary ? `${summary} ${added}`.trim() : added, history: history.slice(-2) }
  }
}

const service = new ScriptedChat()
const accounts = firebaseAccounts({
  apiKey: API_KEY,
  projectId: PROJECT_ID,
  authDomain: `${PROJECT_ID}.firebaseapp.com`,
  emulator: `http://${AUTH_EMULATOR}`,
})
const dodoApiKey = process.env.DODO_API_KEY?.trim()
const dodoWebhookSecret = process.env.DODO_WEBHOOK_SECRET?.trim()
const dodoProProductId = process.env.DODO_PRO_PRODUCT_ID?.trim()
const dodoEnvironment: DodoEnvironment = process.env.DODO_ENV?.trim() === 'live_mode' ? 'live_mode' : 'test_mode'
const billing =
  !live && dodoApiKey && dodoWebhookSecret && dodoProProductId
    ? firestoreBillingService(PROJECT_ID, {
        apiKey: dodoApiKey,
        webhookSecret: dodoWebhookSecret,
        proProductId: dodoProProductId,
        environment: dodoEnvironment,
        returnUrl: process.env.BILLING_RETURN_URL?.trim() || 'http://127.0.0.1:5173/billing',
        priceLabel: process.env.PRO_PRICE_LABEL?.trim() || PRO_PRICE_LABEL,
      })
    : null
function isLoopbackUrl(raw: string | undefined): boolean {
  if (!raw?.trim()) return false
  try {
    const { hostname } = new URL(raw.trim())
    return hostname === '127.0.0.1' || hostname === 'localhost' || hostname === '::1' || hostname === '[::1]'
  } catch {
    return false
  }
}

const localSelfHosted = live && isLoopbackUrl(process.env.MEMO_EM_URL)
const perMinuteLimit = Number(process.env.E2E_CHAT_LIMIT ?? '') || CHAT_LIMIT
const app = createApp(
  {
    getService: live ? productionDependencies().getService : async () => service,
    getAccounts: () => accounts,
    getBilling: () => billing,
    getWebOrigins: () => [WEB_E2E_URL, 'http://127.0.0.1:5000', 'http://127.0.0.1:5173'],
  },
  {
    rateLimiter: new RateLimiter([{ limit: perMinuteLimit, windowMs: 60_000 }]),
    totalRateLimiter: live && !localSelfHosted ? new RateLimiter([{ limit: 20, windowMs: 60 * 60_000 }]) : null,
  },
)

const server = serve({ fetch: app.fetch, hostname: '127.0.0.1', port: live ? 8000 : E2E_PORT }, (info) => {
  console.log(`HomoeoLM e2e server: http://127.0.0.1:${info.port} (${live ? 'live models' : 'scripted'}, billing: ${billing ? 'enabled' : 'disabled'})`)
})

for (const signal of ['SIGINT', 'SIGTERM'] as const) {
  process.once(signal, () => server.close(() => process.exit(0)))
}
