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
    const run = vi.spyOn(commands, 'runPipeline').mockResolvedValue(12)
    const showPage = vi.spyOn(commands, 'show').mockResolvedValue(null)

    receivePipeline({
      kind: 'queued',
      run: 7,
      pages: ['p1', 'p2'],
      stages: ['detect'],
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
    await waitFor(() => expect(run).toHaveBeenCalledWith({ pages: ['p2'] }, ['translate']))
    expect(useKoharuStore.getState().jobs['8']).toBeUndefined()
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
})
