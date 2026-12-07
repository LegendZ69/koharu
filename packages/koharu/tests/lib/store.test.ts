import { describe, expect, it } from 'vitest'

import { receiveDownload, receivePipeline, untranslatedPageIds, useKoharuStore } from '@/lib/store'
import type { PageSummary } from '@koharu/ipc/protocol'

const page = (id: string, texts: number, translated: number): PageSummary => ({
  id,
  size: { width: 100, height: 100 },
  background: null,
  texts,
  translated,
})

describe('editor state', () => {
  it('retains failed downloads until they are dismissed', () => {
    useKoharuStore.setState({ downloads: {} })
    receiveDownload({
      state: { Failed: 'network unavailable' },
      id: 9,
      name: 'weights.bin',
      completed: 0,
      total: 0,
    })
    expect(useKoharuStore.getState().downloads[9]).toMatchObject({
      state: { Failed: 'network unavailable' },
      name: 'weights.bin',
    })

    useKoharuStore.getState().dismissDownload(9)
    expect(useKoharuStore.getState().downloads[9]).toBeUndefined()
  })

  it('defaults paint brush color to pure white (#FFFFFF)', () => {
    expect(useKoharuStore.getState().brush.color).toBe('#FFFFFF')
  })

  it('selects untranslated pages according to whether detect runs', () => {
    const pages = [page('raw', 0, 0), page('partial', 3, 1), page('done', 2, 2)]
    expect(untranslatedPageIds(pages, ['detect', 'translate'])).toEqual(['raw', 'partial'])
    expect(untranslatedPageIds(pages, ['translate'])).toEqual(['partial'])
  })

  it('deduplicates failed pages and preserves failed stages in pipeline order', () => {
    useKoharuStore.setState({ jobs: {} })
    receivePipeline({ kind: 'queued', run: 4, steps: 3 })
    receivePipeline({ kind: 'failed', run: 4, page: 'p2', stage: 'translate', reason: 'timeout' })
    receivePipeline({ kind: 'failed', run: 4, page: 'p2', stage: 'recognize', reason: 'oom' })
    receivePipeline({ kind: 'ended', run: 4, outcome: { kind: 'done' } })
    expect(useKoharuStore.getState().jobs['4']).toMatchObject({
      state: 'failed',
      failed: ['p2'],
      failedStages: ['recognize', 'translate'],
    })
  })
})
