import { describe, expect, it } from 'vitest'

import {
  effectiveJobTotal,
  estimateJobEtaMs,
  receiveDownload,
  receivePipeline,
  retryPlanForJobs,
  untranslatedPageIds,
  useKoharuStore,
} from '@/lib/store'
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
    receivePipeline({
      kind: 'queued',
      run: 4,
      pages: ['p2'],
      stages: ['recognize', 'translate'],
      stage_steps: { recognize: 1, translate: 1 },
      page_stages: { p2: ['recognize', 'translate'] },
      steps: 3,
      started_at_ms: 0,
    })
    receivePipeline({
      kind: 'failed',
      run: 4,
      page: 'p2',
      stage: 'translate',
      batch_id: null,
      elapsed_ms: 5,
      reason: 'timeout',
    })
    receivePipeline({
      kind: 'failed',
      run: 4,
      page: 'p2',
      stage: 'recognize',
      batch_id: null,
      elapsed_ms: 5,
      reason: 'oom',
    })
    receivePipeline({
      kind: 'ended',
      run: 4,
      outcome: { kind: 'done' },
      elapsed_ms: 10,
      peak_ram_bytes: null,
      peak_vram_bytes: null,
      avg_cpu_percent: null,
      tokens: { input: 0, output: 0, cached: 0 },
    })
    expect(useKoharuStore.getState().jobs['4']).toMatchObject({
      state: 'failed',
      failed: ['p2'],
      failedStages: ['recognize', 'translate'],
    })
  })

  it('tracks stage, batch, and page telemetry and computes overlapped lane ETA', () => {
    useKoharuStore.setState({ jobs: {} })
    receivePipeline({
      kind: 'queued',
      run: 9,
      pages: ['p1', 'p2', 'p3'],
      stages: ['detect', 'translate'],
      stage_steps: { detect: 3, translate: 3 },
      page_stages: {
        p1: ['detect', 'translate'],
        p2: ['detect', 'translate'],
        p3: ['detect', 'translate'],
      },
      steps: 6,
      started_at_ms: 1000,
    })
    receivePipeline({
      kind: 'started',
      run: 9,
      page: 'p1',
      stage: 'detect',
      batch_id: null,
      started_at_ms: 1000,
    })
    receivePipeline({
      kind: 'finished',
      run: 9,
      page: 'p1',
      stage: 'detect',
      batch_id: null,
      elapsed_ms: 500,
      queue_wait_ms: 20,
      inference_ms: 480,
      tokens: null,
      resources: { cpu_percent: 45, ram_bytes: 500_000_000, vram_bytes: 1_000_000_000 },
      skipped: false,
    })
    receivePipeline({
      kind: 'batch_started',
      run: 9,
      batch_id: 1,
      stage: 'translate',
      pages: ['p1'],
      model: 'google/gemini-2.5-flash',
      started_at_ms: 1500,
    })
    receivePipeline({
      kind: 'started',
      run: 9,
      page: 'p1',
      stage: 'translate',
      batch_id: 1,
      started_at_ms: 1500,
    })
    receivePipeline({
      kind: 'batch_finished',
      run: 9,
      batch_id: 1,
      stage: 'translate',
      pages: ['p1'],
      elapsed_ms: 1200,
      queue_wait_ms: 0,
      tokens: { input: 1000, output: 300, cached: 200 },
      resources: { cpu_percent: 15, ram_bytes: 520_000_000, vram_bytes: 1_000_000_000 },
      split: false,
    })
    receivePipeline({
      kind: 'finished',
      run: 9,
      page: 'p1',
      stage: 'translate',
      batch_id: 1,
      elapsed_ms: 1200,
      queue_wait_ms: 0,
      inference_ms: 1200,
      tokens: { input: 1000, output: 300, cached: 200 },
      resources: { cpu_percent: 15, ram_bytes: 520_000_000, vram_bytes: 1_000_000_000 },
      skipped: false,
    })

    const job = useKoharuStore.getState().jobs['9']!
    expect(job.completed).toBe(2)
    expect(job.tokens).toEqual({ input: 1000, output: 300, cached: 200 })
    expect(job.batches).toHaveLength(1)
    expect(job.batches[0]).toMatchObject({
      batchId: 1,
      stage: 'translate',
      state: 'done',
      model: 'google/gemini-2.5-flash',
    })
    expect(job.pageStats['p1']?.elapsedMs).toBe(1700)
    // Remaining: detect has 2 * 500 = 1000ms (GPU lane), translate has 2 * 1200 = 2400ms (LLM lane).
    // Overlapped critical path is max(1000, 2400) = 2400ms (not 3400ms!).
    const eta = estimateJobEtaMs(job, 2700)
    expect(eta.perStageMs.detect).toBe(1000)
    expect(eta.perStageMs.translate).toBe(2400)
    expect(eta.overallMs).toBe(2400)
  })

  it('credits wall-clock time once per in-flight batch rather than per active page', () => {
    useKoharuStore.setState({ jobs: {} })
    const pages = ['p1', 'p2', 'p3', 'p4', 'p5', 'p6']
    receivePipeline({
      kind: 'queued',
      run: 11,
      pages,
      stages: ['translate'],
      stage_steps: { translate: 6 },
      page_stages: Object.fromEntries(pages.map((p) => [p, ['translate']])),
      steps: 6,
      started_at_ms: 0,
    })
    // First 2-page batch took 8000ms total -> 4000ms amortized per page.
    for (const p of ['p1', 'p2']) {
      receivePipeline({
        kind: 'finished',
        run: 11,
        page: p,
        stage: 'translate',
        batch_id: 1,
        elapsed_ms: 4000,
        queue_wait_ms: 0,
        inference_ms: 4000,
        tokens: null,
        resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
        skipped: false,
      })
    }
    // Next 4-page batch started at t=8000; 5000ms have elapsed (t=13000).
    receivePipeline({
      kind: 'batch_started',
      run: 11,
      batch_id: 2,
      stage: 'translate',
      pages: ['p3', 'p4', 'p5', 'p6'],
      model: 'google/gemini-2.5-flash',
      started_at_ms: 8000,
    })
    for (const p of ['p3', 'p4', 'p5', 'p6']) {
      receivePipeline({
        kind: 'started',
        run: 11,
        page: p,
        stage: 'translate',
        batch_id: 2,
        started_at_ms: 8000,
      })
    }
    const job = useKoharuStore.getState().jobs['11']!
    // Remaining 4 pages * 4000ms = 16000ms, minus 5000ms wall-clock credit = 11000ms.
    const eta = estimateJobEtaMs(job, 13000)
    expect(eta.perStageMs.translate).toBe(11000)
    expect(eta.overallMs).toBe(11000)
  })

  it('tracks skipped pages separately and clears stuck active/batch/page state on run end', () => {
    useKoharuStore.setState({ jobs: {} })
    receivePipeline({
      kind: 'queued',
      run: 15,
      pages: ['p1', 'p2', 'p3'],
      stages: ['inpaint', 'translate'],
      stage_steps: { inpaint: 3, translate: 3 },
      page_stages: {
        p1: ['inpaint', 'translate'],
        p2: ['inpaint', 'translate'],
        p3: ['inpaint', 'translate'],
      },
      steps: 6,
      started_at_ms: 0,
    })
    receivePipeline({
      kind: 'finished',
      run: 15,
      page: 'p1',
      stage: 'translate',
      batch_id: null,
      elapsed_ms: 0,
      queue_wait_ms: 0,
      inference_ms: 0,
      tokens: null,
      resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
      skipped: true,
    })
    receivePipeline({
      kind: 'batch_started',
      run: 15,
      batch_id: 1,
      stage: 'translate',
      pages: ['p2', 'p3'],
      model: 'google/gemini-2.5-flash',
      started_at_ms: 10,
    })
    receivePipeline({
      kind: 'started',
      run: 15,
      page: 'p2',
      stage: 'translate',
      batch_id: 1,
      started_at_ms: 10,
    })
    receivePipeline({
      kind: 'started',
      run: 15,
      page: 'p3',
      stage: 'inpaint',
      batch_id: null,
      started_at_ms: 10,
    })
    receivePipeline({
      kind: 'ended',
      run: 15,
      outcome: { kind: 'failed', page: 'p2', stage: 'translate', reason: '400 schema too large' },
      elapsed_ms: 50,
      peak_ram_bytes: null,
      peak_vram_bytes: null,
      avg_cpu_percent: null,
      tokens: { input: 0, output: 0, cached: 0 },
    })

    const job = useKoharuStore.getState().jobs['15']!
    expect(job.stageStats.translate).toMatchObject({
      completed: 0,
      skipped: 1,
      active: 0,
      total: 3,
    })
    expect(job.stageStats.inpaint).toMatchObject({ active: 0 })
    expect(job.batches[0]?.state).toBe('failed')
    expect(job.pageStats['p1']?.stages.translate?.state).toBe('skipped')
    expect(job.pageStats['p2']?.stages.translate?.state).toBe('failed')
    expect(job.pageStats['p3']?.stages.inpaint).toBeUndefined()
  })

  it('builds a retry plan that resumes all unfinished pages and downstream stages', () => {
    useKoharuStore.setState({ jobs: {} })
    receivePipeline({
      kind: 'queued',
      run: 21,
      pages: ['p1', 'p2', 'p3'],
      stages: ['detect', 'recognize', 'inpaint', 'translate'],
      stage_steps: { detect: 3, recognize: 3, inpaint: 3, translate: 3 },
      page_stages: {
        p1: ['detect', 'recognize', 'inpaint', 'translate'],
        p2: ['detect', 'recognize', 'inpaint', 'translate'],
        p3: ['detect', 'recognize', 'inpaint', 'translate'],
      },
      steps: 12,
      started_at_ms: 0,
    })
    // Page 1 completed all 4 stages.
    for (const stage of ['detect', 'recognize', 'inpaint', 'translate'] as const) {
      receivePipeline({
        kind: 'finished',
        run: 21,
        page: 'p1',
        stage,
        batch_id: null,
        elapsed_ms: 10,
        queue_wait_ms: 0,
        inference_ms: 10,
        tokens: null,
        resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
        skipped: false,
      })
    }
    // Page 2 finished detect+recognize, failed translate, never finished inpaint.
    for (const stage of ['detect', 'recognize'] as const) {
      receivePipeline({
        kind: 'finished',
        run: 21,
        page: 'p2',
        stage,
        batch_id: null,
        elapsed_ms: 10,
        queue_wait_ms: 0,
        inference_ms: 10,
        tokens: null,
        resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
        skipped: false,
      })
    }
    // Page 3 only finished detect; recognize, inpaint, translate did not finish.
    receivePipeline({
      kind: 'finished',
      run: 21,
      page: 'p3',
      stage: 'detect',
      batch_id: null,
      elapsed_ms: 10,
      queue_wait_ms: 0,
      inference_ms: 10,
      tokens: null,
      resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
      skipped: false,
    })
    receivePipeline({
      kind: 'ended',
      run: 21,
      outcome: { kind: 'failed', page: 'p2', stage: 'translate', reason: 'network' },
      elapsed_ms: 100,
      peak_ram_bytes: null,
      peak_vram_bytes: null,
      avg_cpu_percent: null,
      tokens: { input: 0, output: 0, cached: 0 },
    })

    const job = useKoharuStore.getState().jobs['21']!
    const plan = retryPlanForJobs([job], new Set(['p1', 'p2', 'p3']))
    expect(plan).toEqual({
      pages: ['p2', 'p3'],
      stages: ['recognize', 'inpaint', 'translate'],
      jobIds: ['21'],
      runIds: [21],
    })
  })

  it('keeps running other stages when translation halts, retries in-place cleanly, and ignores pre-skipped stages', () => {
    useKoharuStore.setState({ jobs: {} })
    const pages = ['p1', 'p2', 'p3']
    receivePipeline({
      kind: 'queued',
      run: 31,
      pages,
      stages: ['detect', 'recognize', 'inpaint', 'translate'],
      stage_steps: { detect: 2, recognize: 2, inpaint: 2, translate: 3 },
      // p1 already finished detect/recognize/inpaint in an earlier run; only translate was planned.
      page_stages: {
        p1: ['translate'],
        p2: ['detect', 'recognize', 'inpaint', 'translate'],
        p3: ['detect', 'recognize', 'inpaint', 'translate'],
      },
      steps: 9,
      started_at_ms: 0,
    })
    for (const stage of ['detect', 'recognize', 'inpaint'] as const) {
      receivePipeline({
        kind: 'finished',
        run: 31,
        page: 'p2',
        stage,
        batch_id: null,
        elapsed_ms: 1000,
        queue_wait_ms: 0,
        inference_ms: 1000,
        tokens: null,
        resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
        skipped: false,
      })
    }
    receivePipeline({
      kind: 'batch_started',
      run: 31,
      batch_id: 7,
      stage: 'translate',
      pages: ['p1'],
      model: 'gemini/gemini-4-neon',
      started_at_ms: 3000,
    })
    receivePipeline({
      kind: 'started',
      run: 31,
      page: 'p1',
      stage: 'translate',
      batch_id: 7,
      started_at_ms: 3000,
    })
    receivePipeline({
      kind: 'batch_finished',
      run: 31,
      batch_id: 7,
      stage: 'translate',
      pages: ['p1'],
      elapsed_ms: 500,
      queue_wait_ms: 0,
      tokens: null,
      resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
      split: false,
    })
    receivePipeline({
      kind: 'failed',
      run: 31,
      page: 'p1',
      stage: 'translate',
      batch_id: 7,
      elapsed_ms: 500,
      reason: 'translate failed: status 402 Payment Required',
    })
    receivePipeline({
      kind: 'stage_failed',
      run: 31,
      page: 'p1',
      stage: 'translate',
      reason: 'translate failed: status 402 Payment Required',
      dropped_steps: 2,
    })

    const midJob = useKoharuStore.getState().jobs['31']!
    expect(midJob.state).toBe('running')
    expect(midJob.batches[0]?.state).toBe('failed')
    expect(midJob.stageStats.translate).toMatchObject({ halted: true, active: 0, failed: 1 })
    expect(effectiveJobTotal(midJob)).toBe(7)
    // Remaining GPU stages on p3: detect (1000) + recognize (1000) + inpaint (1000) = 3000ms.
    const eta = estimateJobEtaMs(midJob, 4000)
    expect(eta.perStageMs.translate).toBeUndefined()
    expect(eta.overallMs).toBe(3000)
    // Even while still running, retryPlanForJobs exposes ONLY the halted translate stage.
    expect(retryPlanForJobs([midJob], new Set(pages))).toEqual({
      pages: ['p1', 'p2', 'p3'],
      stages: ['translate'],
      jobIds: ['31'],
      runIds: [31],
    })

    // Retrying translate in-place clears halted state/error and restores step totals cleanly.
    receivePipeline({
      kind: 'stage_retried',
      run: 31,
      stage: 'translate',
      pages: ['p1', 'p2', 'p3'],
      retried_failed: 1,
      restored_steps: 2,
    })
    const resumed = useKoharuStore.getState().jobs['31']!
    expect(resumed.state).toBe('running')
    expect(resumed.completed).toBe(3)
    expect(resumed.haltedSteps).toBe(0)
    expect(effectiveJobTotal(resumed)).toBe(9)
    expect(resumed.failed).toEqual([])
    expect(resumed.error).toBeNull()
    expect(resumed.stageStats.translate).toMatchObject({ halted: false, failed: 0, error: null })
    expect(resumed.pageStats['p1']?.stages.translate).toBeUndefined()

    // Suppose p1 now succeeds translate, then p2 hits 402 again and p3 finishes GPU stages.
    receivePipeline({
      kind: 'finished',
      run: 31,
      page: 'p1',
      stage: 'translate',
      batch_id: 8,
      elapsed_ms: 400,
      queue_wait_ms: 0,
      inference_ms: 400,
      tokens: null,
      resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
      skipped: false,
    })
    receivePipeline({
      kind: 'failed',
      run: 31,
      page: 'p2',
      stage: 'translate',
      batch_id: 9,
      elapsed_ms: 400,
      reason: 'translate failed: status 402 Payment Required',
    })
    receivePipeline({
      kind: 'stage_failed',
      run: 31,
      page: 'p2',
      stage: 'translate',
      reason: 'translate failed: status 402 Payment Required',
      dropped_steps: 1,
    })
    for (const stage of ['detect', 'recognize', 'inpaint'] as const) {
      receivePipeline({
        kind: 'finished',
        run: 31,
        page: 'p3',
        stage,
        batch_id: null,
        elapsed_ms: 1000,
        queue_wait_ms: 0,
        inference_ms: 1000,
        tokens: null,
        resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
        skipped: false,
      })
    }
    receivePipeline({
      kind: 'ended',
      run: 31,
      outcome: {
        kind: 'failed',
        page: 'p2',
        stage: 'translate',
        reason: 'translate failed: status 402 Payment Required',
      },
      elapsed_ms: 9500,
      peak_ram_bytes: null,
      peak_vram_bytes: null,
      avg_cpu_percent: null,
      tokens: { input: 0, output: 0, cached: 0 },
    })

    const doneJob = useKoharuStore.getState().jobs['31']!
    expect(doneJob.state).toBe('failed')
    // p1 (pre-skipped GPU stages + finished translate) must NOT appear in retryPlan,
    // and only translate (not detect/recognize/inpaint) is needed for p2 and p3.
    expect(retryPlanForJobs([doneJob], new Set(pages))).toEqual({
      pages: ['p2', 'p3'],
      stages: ['translate'],
      jobIds: ['31'],
      runIds: [31],
    })
  })

  it('tracks stage_retrying status and clears it when the batch finishes', () => {
    receivePipeline({
      kind: 'queued',
      run: 40,
      pages: ['p1', 'p2'],
      stages: ['translate'],
      stage_steps: { translate: 2 },
      page_stages: { p1: ['translate'], p2: ['translate'] },
      steps: 2,
      started_at_ms: 1000,
    })
    receivePipeline({
      kind: 'batch_started',
      run: 40,
      batch_id: 1,
      stage: 'translate',
      pages: ['p1', 'p2'],
      model: 'vertexai/gemini-4-neon',
      started_at_ms: 1100,
    })
    receivePipeline({
      kind: 'stage_retrying',
      run: 40,
      stage: 'translate',
      batch_id: 1,
      pages: ['p1', 'p2'],
      attempt: 3,
      status: 429,
      retry_at_ms: 16_000,
      wait_ms: 8000,
      reason: 'status 429 Too Many Requests',
    })

    const retrying = useKoharuStore.getState().jobs['40']?.stageStats.translate?.retrying
    expect(retrying).toEqual({
      attempt: 3,
      status: 429,
      retryAt: 16_000,
      waitMs: 8000,
      reason: 'status 429 Too Many Requests',
    })

    receivePipeline({
      kind: 'batch_finished',
      run: 40,
      batch_id: 1,
      stage: 'translate',
      pages: ['p1', 'p2'],
      elapsed_ms: 20_000,
      queue_wait_ms: 0,
      tokens: null,
      resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
      split: false,
    })

    expect(useKoharuStore.getState().jobs['40']?.stageStats.translate?.retrying).toBeNull()
  })
})
