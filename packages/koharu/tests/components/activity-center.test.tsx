import { QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ActivityCenter } from '@/components/editor/ActivityCenter'
import { projectKey, queryClient } from '@/lib/queries'
import { receiveDownload, receivePipeline, useKoharuStore } from '@/lib/store'
import translations from '@/public/locales/en-US/translation.json'
import { commands } from '@koharu/ipc/protocol'

const model = { id: 1, name: 'model.gguf', total: 6.8e9, state: 'Running' as const }
const waiting = translations.activity.waitingForConnection

function show() {
  render(
    <QueryClientProvider client={queryClient}>
      <ActivityCenter />
    </QueryClientProvider>,
  )
}

/** A second passes, in which each of `downloads` is told. */
function second(...downloads: Parameters<typeof receiveDownload>[0][]) {
  act(() => downloads.forEach(receiveDownload))
  act(() => void vi.advanceTimersByTime(1000))
}

describe('a download under way', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('waits once nothing arrives, until bytes come again', () => {
    receiveDownload({ ...model, completed: 1.4e9 })
    show()
    let completed = 1.4e9

    second({ ...model, completed: (completed += 3.2e6) })
    expect(screen.queryByText(waiting)).not.toBeInTheDocument()

    for (let idle = 0; idle < 3; idle++) second()
    expect(screen.getByText(waiting)).toBeInTheDocument()

    second({ ...model, completed: (completed += 3.2e6) })
    expect(screen.queryByText(waiting)).not.toBeInTheDocument()
  })

  it('counts the last bytes of a file that finishes beside another', () => {
    const other = { id: 2, name: 'other.gguf', total: 1e9, state: 'Running' as const }
    receiveDownload({ ...model, completed: 0 })
    receiveDownload({ ...other, completed: 1e9 - 2e6 })
    show()
    second({ ...model, completed: 1e6 }, { ...other, completed: 1e9, state: 'Finished' })
    expect(screen.getByText('3.0 MB/s')).toBeInTheDocument()
  })
})

describe('pipeline job actions', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    useKoharuStore.setState({ jobs: {}, downloads: {} })
  })

  it('stops a single run by id and retries failed pages on their failed stages', async () => {
    queryClient.setQueryData(projectKey, {
      name: 'Book',
      page: 'p1',
      pages: [
        { id: 'p1', size: { width: 100, height: 100 }, background: null, texts: 1, translated: 1 },
        { id: 'p2', size: { width: 100, height: 100 }, background: null, texts: 1, translated: 0 },
      ],
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    const stop = vi.spyOn(commands, 'stopPipeline').mockResolvedValue(null)
    const retry = vi.spyOn(commands, 'retryPipeline').mockResolvedValue(12)
    const showPage = vi.spyOn(commands, 'show').mockResolvedValue(null)

    receivePipeline({
      kind: 'queued',
      run: 7,
      pages: ['p1', 'p2'],
      stages: ['detect'],
      stage_steps: { detect: 2 },
      page_stages: { p1: ['detect'], p2: ['detect'] },
      steps: 2,
      started_at_ms: 0,
    })
    receivePipeline({
      kind: 'started',
      run: 7,
      page: 'p1',
      stage: 'detect',
      batch_id: null,
      started_at_ms: 1,
    })
    receivePipeline({
      kind: 'queued',
      run: 8,
      pages: ['p2'],
      stages: ['translate'],
      stage_steps: { translate: 1 },
      page_stages: { p2: ['translate'] },
      steps: 1,
      started_at_ms: 2,
    })
    receivePipeline({
      kind: 'failed',
      run: 8,
      page: 'p2',
      stage: 'translate',
      batch_id: null,
      elapsed_ms: 10,
      reason: 'blocked',
    })
    receivePipeline({
      kind: 'ended',
      run: 8,
      outcome: { kind: 'done' },
      elapsed_ms: 10,
      peak_ram_bytes: null,
      peak_vram_bytes: null,
      avg_cpu_percent: null,
      tokens: { input: 0, output: 0, cached: 0 },
    })
    show()

    fireEvent.click(screen.getByRole('button', { name: translations.activity.stop }))
    await waitFor(() => expect(stop).toHaveBeenCalledWith(7))

    fireEvent.click(screen.getByRole('button', { name: 'Page 2' }))
    await waitFor(() => expect(showPage).toHaveBeenCalledWith('p2', null))

    fireEvent.click(screen.getByRole('button', { name: translations.activity.retry }))
    await waitFor(() => expect(retry).toHaveBeenCalledWith(8))
    await waitFor(() => expect(useKoharuStore.getState().jobs['8']).toBeUndefined())
  })

  it('excludes textless skipped pages from translated count and delegates retry to retryPipeline', async () => {
    queryClient.setQueryData(projectKey, {
      name: 'Book',
      page: 'p1',
      pages: [
        { id: 'p1', size: { width: 100, height: 100 }, background: null, texts: 0, translated: 0 },
        { id: 'p2', size: { width: 100, height: 100 }, background: null, texts: 4, translated: 0 },
        { id: 'p3', size: { width: 100, height: 100 }, background: null, texts: 3, translated: 0 },
      ],
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    const retry = vi.spyOn(commands, 'retryPipeline').mockResolvedValue(22)

    receivePipeline({
      kind: 'queued',
      run: 19,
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
    // p1 has no text, so both inpaint and translate skip it.
    for (const stage of ['inpaint', 'translate'] as const) {
      receivePipeline({
        kind: 'finished',
        run: 19,
        page: 'p1',
        stage,
        batch_id: null,
        elapsed_ms: 0,
        queue_wait_ms: 0,
        inference_ms: 0,
        tokens: null,
        resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
        skipped: true,
      })
    }
    // p2 failed translation while p3 never finished inpaint or translate.
    receivePipeline({
      kind: 'failed',
      run: 19,
      page: 'p2',
      stage: 'translate',
      batch_id: null,
      elapsed_ms: 10,
      reason: 'schema limit',
    })
    receivePipeline({
      kind: 'ended',
      run: 19,
      outcome: { kind: 'failed', page: 'p2', stage: 'translate', reason: 'schema limit' },
      elapsed_ms: 20,
      peak_ram_bytes: null,
      peak_vram_bytes: null,
      avg_cpu_percent: null,
      tokens: { input: 0, output: 0, cached: 0 },
    })

    show()

    // Translation shows 0/2 (excluding the 1 textless skipped page) instead of 1/3.
    expect(screen.getAllByText('0/2').length).toBeGreaterThanOrEqual(2)
    expect(screen.getAllByText('1 skipped').length).toBeGreaterThanOrEqual(2)

    // Retry invokes backend retryPipeline for run 19 and dismisses the superseded card.
    fireEvent.click(screen.getByRole('button', { name: translations.activity.retry }))
    await waitFor(() => expect(retry).toHaveBeenCalledWith(19))
    await waitFor(() => expect(useKoharuStore.getState().jobs['19']).toBeUndefined())
  })

  it('expands job details by default with a bounded scrollable viewport', () => {
    queryClient.setQueryData(projectKey, {
      name: 'Book',
      page: 'p1',
      pages: [
        { id: 'p1', size: { width: 100, height: 100 }, background: null, texts: 1, translated: 0 },
        { id: 'p2', size: { width: 100, height: 100 }, background: null, texts: 1, translated: 0 },
      ],
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    receivePipeline({
      kind: 'queued',
      run: 10,
      pages: ['p1', 'p2'],
      stages: ['detect', 'recognize', 'inpaint', 'translate'],
      stage_steps: { detect: 2, recognize: 2, inpaint: 2, translate: 2 },
      page_stages: {
        p1: ['detect', 'recognize', 'inpaint', 'translate'],
        p2: ['detect', 'recognize', 'inpaint', 'translate'],
      },
      steps: 8,
      started_at_ms: 1000,
    })
    receivePipeline({
      kind: 'started',
      run: 10,
      page: 'p1',
      stage: 'detect',
      batch_id: null,
      started_at_ms: 1000,
    })
    const { container } = render(
      <QueryClientProvider client={queryClient}>
        <ActivityCenter />
      </QueryClientProvider>,
    )

    const toggle = screen.getByRole('button', { name: translations.activity.telemetry.details })
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText(`${translations.activity.telemetry.stages} (4)`)).toBeInTheDocument()

    const viewport = container.querySelector('[data-slot="scroll-area-viewport"]')
    expect(viewport).not.toBeNull()
    expect(viewport?.className).toContain('max-h-')
    expect(viewport?.className).toContain('overscroll-contain')

    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
  })

  it('shows an inline error, halted badge, and in-place retry while remaining stages keep running', async () => {
    queryClient.setQueryData(projectKey, {
      name: 'Book',
      page: 'p1',
      pages: [
        { id: 'p1', size: { width: 100, height: 100 }, background: null, texts: 2, translated: 0 },
        { id: 'p2', size: { width: 100, height: 100 }, background: null, texts: 2, translated: 0 },
      ],
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    const retry = vi.spyOn(commands, 'retryPipeline').mockResolvedValue(33)
    receivePipeline({
      kind: 'queued',
      run: 33,
      pages: ['p1', 'p2'],
      stages: ['detect', 'translate'],
      stage_steps: { detect: 2, translate: 2 },
      page_stages: { p1: ['detect', 'translate'], p2: ['detect', 'translate'] },
      steps: 4,
      started_at_ms: 1000,
    })
    receivePipeline({
      kind: 'finished',
      run: 33,
      page: 'p1',
      stage: 'detect',
      batch_id: null,
      elapsed_ms: 500,
      queue_wait_ms: 0,
      inference_ms: 500,
      tokens: null,
      resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
      skipped: false,
    })
    receivePipeline({
      kind: 'started',
      run: 33,
      page: 'p2',
      stage: 'detect',
      batch_id: null,
      started_at_ms: 1500,
    })
    receivePipeline({
      kind: 'failed',
      run: 33,
      page: 'p1',
      stage: 'translate',
      batch_id: null,
      elapsed_ms: 200,
      reason: 'translate failed: status 402 Payment Required',
    })
    receivePipeline({
      kind: 'stage_failed',
      run: 33,
      page: 'p1',
      stage: 'translate',
      reason: 'translate failed: status 402 Payment Required',
      dropped_steps: 1,
    })

    show()

    // Job stays running with its Stop button while showing the translation error, Failed badge, and Retry button.
    expect(screen.getByRole('button', { name: translations.activity.stop })).toBeInTheDocument()
    expect(screen.getByRole('alert')).toHaveTextContent(
      'translate failed: status 402 Payment Required',
    )
    expect(screen.getByText(translations.activity.telemetry.batchState.failed)).toBeInTheDocument()

    // Clicking Retry resumes in-place on run 33 without dismissing the active running job.
    fireEvent.click(screen.getByRole('button', { name: translations.activity.retry }))
    await waitFor(() => expect(retry).toHaveBeenCalledWith(33))
    expect(useKoharuStore.getState().jobs['33']?.state).toBe('running')
  })

  it('shows a live 429 auto-retry banner and stage badge while backing off, then clears on success', () => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-12-22T03:00:00.000Z'))
    try {
      const now = Date.now()
      receivePipeline({
        kind: 'queued',
        run: 44,
        pages: ['p1'],
        stages: ['translate'],
        stage_steps: { translate: 1 },
        page_stages: { p1: ['translate'] },
        steps: 1,
        started_at_ms: now,
      })
      receivePipeline({
        kind: 'started',
        run: 44,
        page: 'p1',
        stage: 'translate',
        batch_id: 1,
        started_at_ms: now,
      })
      receivePipeline({
        kind: 'stage_retrying',
        run: 44,
        stage: 'translate',
        batch_id: 1,
        pages: ['p1'],
        attempt: 4,
        status: 429,
        retry_at_ms: now + 15_000,
        wait_ms: 15_000,
        reason: 'status 429 Too Many Requests: RESOURCE_EXHAUSTED',
      })

      show()

      expect(screen.getByRole('status')).toHaveTextContent(
        'Rate limited (429) — retrying in 15s (attempt 4)',
      )
      expect(screen.getByText('429 · 15s')).toBeInTheDocument()

      act(() => void vi.advanceTimersByTime(5000))
      expect(screen.getByRole('status')).toHaveTextContent(
        'Rate limited (429) — retrying in 10s (attempt 4)',
      )

      act(() => {
        receivePipeline({
          kind: 'finished',
          run: 44,
          page: 'p1',
          stage: 'translate',
          batch_id: 1,
          elapsed_ms: 20_000,
          queue_wait_ms: 0,
          inference_ms: 20_000,
          tokens: null,
          resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
          skipped: false,
        })
      })
      expect(screen.queryByRole('status')).not.toBeInTheDocument()
    } finally {
      vi.useRealTimers()
    }
  })

  it('shows Resume on a stopped run with unfinished steps and resumes via retryPipeline', async () => {
    queryClient.setQueryData(projectKey, {
      name: 'Book',
      page: 'p1',
      pages: [
        { id: 'p1', size: { width: 100, height: 100 }, background: null, texts: 2, translated: 0 },
        { id: 'p2', size: { width: 100, height: 100 }, background: null, texts: 0, translated: 0 },
      ],
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    const retry = vi.spyOn(commands, 'retryPipeline').mockResolvedValue(55)

    receivePipeline({
      kind: 'queued',
      run: 51,
      pages: ['p1', 'p2'],
      stages: ['detect', 'translate'],
      stage_steps: { detect: 2, translate: 2 },
      page_stages: { p1: ['detect', 'translate'], p2: ['detect', 'translate'] },
      steps: 4,
      started_at_ms: 0,
    })
    receivePipeline({
      kind: 'finished',
      run: 51,
      page: 'p1',
      stage: 'detect',
      batch_id: null,
      elapsed_ms: 100,
      queue_wait_ms: 0,
      inference_ms: 100,
      tokens: null,
      resources: { cpu_percent: null, ram_bytes: null, vram_bytes: null },
      skipped: false,
    })
    receivePipeline({
      kind: 'ended',
      run: 51,
      outcome: { kind: 'stopped' },
      elapsed_ms: 120,
      peak_ram_bytes: null,
      peak_vram_bytes: null,
      avg_cpu_percent: null,
      tokens: { input: 0, output: 0, cached: 0 },
    })

    show()

    const resumeBtn = screen.getByRole('button', { name: translations.activity.resume })
    expect(resumeBtn).toBeInTheDocument()
    fireEvent.click(resumeBtn)
    await waitFor(() => expect(retry).toHaveBeenCalledWith(51))
    await waitFor(() => expect(useKoharuStore.getState().jobs['51']).toBeUndefined())
  })

  it('caps large failed page lists with a toggle and keeps Activity bounded inside the right column', () => {
    const pages = Array.from({ length: 181 }, (_, idx) => ({
      id: `p${idx + 1}`,
      size: { width: 100, height: 100 },
      background: null,
      texts: 2,
      translated: 0,
    }))
    queryClient.setQueryData(projectKey, {
      name: 'Book',
      page: 'p1',
      pages,
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    const pageIds = pages.map((p) => p.id)
    receivePipeline({
      kind: 'queued',
      run: 91,
      pages: pageIds,
      stages: ['translate'],
      stage_steps: { translate: 181 },
      page_stages: Object.fromEntries(pageIds.map((id) => [id, ['translate'] as const])),
      steps: 181,
      started_at_ms: 0,
    })
    for (const id of pageIds) {
      receivePipeline({
        kind: 'failed',
        run: 91,
        page: id,
        stage: 'translate',
        batch_id: null,
        elapsed_ms: 5,
        reason: 'translate failed',
      })
    }
    receivePipeline({
      kind: 'ended',
      run: 91,
      outcome: { kind: 'failed', page: 'p1', stage: 'translate', reason: 'translate failed' },
      elapsed_ms: 20,
      peak_ram_bytes: null,
      peak_vram_bytes: null,
      avg_cpu_percent: null,
      tokens: { input: 0, output: 0, cached: 0 },
    })

    show()

    const aside = screen.getByRole('complementary', { name: translations.activity.title })
    expect(aside.className).toContain('w-80')
    expect(aside.className).toContain('max-h-[min(32rem,calc(100%-5.5rem))]')

    expect(screen.getByRole('button', { name: 'Page 1' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Page 12' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Page 13' })).not.toBeInTheDocument()

    const moreBtn = screen.getByRole('button', { name: '+169 more' })
    fireEvent.click(moreBtn)
    expect(screen.getByRole('button', { name: 'Page 181' })).toBeInTheDocument()
    const failedList = screen.getByTestId('failed-pages-list')
    expect(failedList.className).toContain('max-h-24')
    expect(failedList.className).toContain('overflow-y-auto')

    fireEvent.click(screen.getByRole('button', { name: 'Show less' }))
    expect(screen.queryByRole('button', { name: 'Page 181' })).not.toBeInTheDocument()
  })
})

describe('read mode auto-hide/show', () => {
  afterEach(() => {
    vi.restoreAllMocks()
    useKoharuStore.setState({ reading: false, jobs: {}, downloads: {} })
  })

  it('auto-hides in Read mode and reveals only when hovering near bottom-right, over the panel, or via keyboard focus', () => {
    receivePipeline({
      kind: 'queued',
      run: 77,
      pages: ['p1'],
      stages: ['translate'],
      stage_steps: { translate: 1 },
      page_stages: { p1: ['translate'] },
      steps: 1,
      started_at_ms: 0,
    })
    useKoharuStore.setState({ reading: true })

    show()

    const aside = screen.getByRole('complementary', { name: translations.activity.title })
    expect(aside).toHaveAttribute('data-visible', 'false')
    expect(aside).not.toHaveAttribute('data-liquid-glass')
    expect(aside.className).toContain('opacity-0')
    expect(aside.className).toContain('pointer-events-none')

    // Moving the pointer near the bottom-center (over ReaderBar) or bottom-left keeps Activity hidden.
    fireEvent.pointerMove(window, {
      clientX: window.innerWidth / 2,
      clientY: window.innerHeight - 24,
    })
    expect(aside).toHaveAttribute('data-visible', 'false')
    expect(aside).not.toHaveAttribute('data-liquid-glass')

    fireEvent.pointerMove(window, { clientX: 24, clientY: window.innerHeight - 24 })
    expect(aside).toHaveAttribute('data-visible', 'false')

    // Moving near the right edge above the bottom-right corner also keeps Activity hidden.
    fireEvent.pointerMove(window, { clientX: window.innerWidth - 24, clientY: 200 })
    expect(aside).toHaveAttribute('data-visible', 'false')

    // Moving the pointer near the bottom-right corner reveals Activity.
    fireEvent.pointerMove(window, {
      clientX: window.innerWidth - 24,
      clientY: window.innerHeight - 24,
    })
    expect(aside).toHaveAttribute('data-visible', 'true')
    expect(aside).toHaveAttribute('data-liquid-glass', 'surface')
    expect(aside.className).toContain('opacity-100')
    expect(aside.className).not.toContain('pointer-events-none')

    // Moving onto the expanded Activity panel keeps it visible even above the bottom-right corner.
    fireEvent.pointerEnter(aside)
    fireEvent.pointerMove(aside, { clientX: window.innerWidth - 40, clientY: 160 })
    expect(aside).toHaveAttribute('data-visible', 'true')

    // Clicking the trigger to collapse with the mouse must not pin Activity visible after leaving.
    const trigger = screen.getByRole('button', { name: translations.activity.title })
    fireEvent.pointerDown(trigger)
    fireEvent.mouseDown(trigger)
    fireEvent.focus(trigger)
    fireEvent.pointerUp(trigger)
    fireEvent.click(trigger)
    fireEvent.pointerLeave(aside)
    fireEvent.pointerMove(window, { clientX: window.innerWidth / 2, clientY: 160 })
    expect(aside).toHaveAttribute('data-visible', 'false')
    expect(aside).not.toHaveAttribute('data-liquid-glass')

    // Keyboard focus reveals Activity and blur hides it again.
    fireEvent.focus(trigger)
    expect(aside).toHaveAttribute('data-visible', 'true')
    fireEvent.blur(trigger, { relatedTarget: document.body })
    expect(aside).toHaveAttribute('data-visible', 'false')

    // Leaving Read mode restores permanent visibility in Edit mode.
    act(() => useKoharuStore.setState({ reading: false }))
    expect(aside).toHaveAttribute('data-visible', 'true')
    expect(aside).toHaveAttribute('data-liquid-glass', 'surface')
  })
})
