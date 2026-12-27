// The web app keeps its own copy of src/contracts.ts. When checked out beside this repository,
// this test fails until a contract change reaches it too.
import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { expect, it } from 'vitest'

const CONTRACTS = fileURLToPath(new URL('../src/contracts.ts', import.meta.url))
const WEB_CONTRACTS_CANDIDATES = [
  fileURLToPath(new URL('../../HomoeoLM-web/src/web/contracts.ts', import.meta.url)),
  fileURLToPath(new URL('../../HomeoRemedica-web/src/web/contracts.ts', import.meta.url)),
]
const WEB_CONTRACTS = WEB_CONTRACTS_CANDIDATES.find((path) => existsSync(path))

it.skipIf(!WEB_CONTRACTS)(
  'HomoeoLM-web has the same contracts; run `npm run contracts` there and commit it',
  () => {
    expect(readFileSync(WEB_CONTRACTS!, 'utf8')).toBe(readFileSync(CONTRACTS, 'utf8'))
  },
)
