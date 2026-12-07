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

    receivePipeline({ kind: 'queued', run: 7, steps: 2 })
    receivePipeline({ kind: 'started', run: 7, page: 'p1', stage: 'detect' })
    receivePipeline({ kind: 'queued', run: 8, steps: 1 })
    receivePipeline({ kind: 'failed', run: 8, page: 'p2', stage: 'translate', reason: 'blocked' })
    receivePipeline({ kind: 'ended', run: 8, outcome: { kind: 'done' } })
    show()

    fireEvent.click(screen.getByRole('button', { name: translations.activity.stop }))
    await waitFor(() => expect(stop).toHaveBeenCalledWith(7))

    fireEvent.click(screen.getByRole('button', { name: 'Page 2' }))
    await waitFor(() => expect(showPage).toHaveBeenCalledWith('p2', null))

    fireEvent.click(screen.getByRole('button', { name: translations.activity.retry }))
    await waitFor(() => expect(run).toHaveBeenCalledWith({ pages: ['p2'] }, ['translate']))
    expect(useKoharuStore.getState().jobs['8']).toBeUndefined()
  })
})
