import { QueryClientProvider } from '@tanstack/react-query'
import { act, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'

import { HistoryWindow } from '@/components/editor/HistoryWindow'
import { Reader } from '@/components/editor/Reader'
import { projectKey, queryClient, type ProjectView } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { commands } from '@koharu/ipc/protocol'

function seedProject(): ProjectView {
  const project: ProjectView = {
    name: 'Uramichi Fudousan',
    page: 'p1',
    pages: [
      { id: 'p1', size: { width: 800, height: 1200 }, background: null, texts: 2, translated: 2 },
      { id: 'p2', size: { width: 800, height: 1200 }, background: null, texts: 1, translated: 1 },
    ],
    history: { current: 1, steps: ['translate'] },
    meta: { styles: {} },
    revisions: { p1: 'r1', p2: 'r1' },
  }
  queryClient.setQueryData(projectKey, project)
  return project
}

describe('Reader', () => {
  it('defaults to continuous vertical scroll and fit width with readable controls', async () => {
    seedProject()
    const imageSpy = vi
      .spyOn(commands, 'getPageImage')
      .mockResolvedValue(new Uint8Array([0xff, 0xd8, 0xff]).buffer)
    vi.spyOn(commands, 'setViewport').mockResolvedValue(null)
    vi.spyOn(commands, 'setOriginal').mockResolvedValue(null)
    vi.spyOn(commands, 'fitWidth').mockResolvedValue(null)
    vi.spyOn(commands, 'fit').mockResolvedValue(null)
    vi.spyOn(commands, 'show').mockResolvedValue(null)

    render(
      <QueryClientProvider client={queryClient}>
        <Reader />
      </QueryClientProvider>,
    )

    expect(screen.getByTestId('reader-continuous')).toBeInTheDocument()
    const bar = screen.getByTestId('reader-bar')
    expect(bar).toHaveClass('bg-[var(--surface-floating)]/95', 'text-foreground', 'rounded-full')
    expect(bar).not.toHaveAttribute('data-liquid-glass')
    expect(screen.getByRole('button', { name: 'Continuous scroll' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
    expect(screen.getByRole('button', { name: 'Fit Width' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
    expect(screen.getByText('1 / 2')).toBeInTheDocument()

    await waitFor(() => expect(imageSpy).toHaveBeenCalledWith('p1', false, expect.any(Number)))
  })

  it('switches between continuous, single page, and fit window modes', async () => {
    const user = userEvent.setup()
    seedProject()
    vi.spyOn(commands, 'getPageImage').mockResolvedValue(new Uint8Array([0xff, 0xd8, 0xff]).buffer)
    vi.spyOn(commands, 'setViewport').mockResolvedValue(null)
    vi.spyOn(commands, 'setOriginal').mockResolvedValue(null)
    const fitWidthSpy = vi.spyOn(commands, 'fitWidth').mockResolvedValue(null)
    const fitSpy = vi.spyOn(commands, 'fit').mockResolvedValue(null)
    vi.spyOn(commands, 'show').mockResolvedValue(null)

    render(
      <QueryClientProvider client={queryClient}>
        <Reader />
      </QueryClientProvider>,
    )

    await user.click(screen.getByRole('button', { name: 'Single page' }))
    expect(screen.queryByTestId('reader-continuous')).not.toBeInTheDocument()
    await waitFor(() => expect(fitWidthSpy).toHaveBeenCalled())

    await user.click(screen.getByRole('button', { name: 'Fit Width' }))
    await waitFor(() => expect(fitSpy).toHaveBeenCalled())
    expect(useKoharuStore.getState().readerFit).toBe('window')
  })

  it('toggles borderless reading from the reader bar and exits on Escape', async () => {
    const user = userEvent.setup()
    seedProject()
    useKoharuStore.setState({ readerBorderless: false, readerLayout: 'continuous' })
    vi.spyOn(commands, 'getPageImage').mockResolvedValue(new Uint8Array([0xff, 0xd8, 0xff]).buffer)
    vi.spyOn(commands, 'setViewport').mockResolvedValue(null)
    vi.spyOn(commands, 'setOriginal').mockResolvedValue(null)
    vi.spyOn(commands, 'show').mockResolvedValue(null)

    render(
      <QueryClientProvider client={queryClient}>
        <Reader />
      </QueryClientProvider>,
    )

    const borderlessButton = screen.getByRole('button', { name: 'Borderless' })
    expect(borderlessButton).toHaveAttribute('aria-pressed', 'false')

    await user.click(borderlessButton)
    expect(useKoharuStore.getState().readerBorderless).toBe(true)
    expect(borderlessButton).toHaveAttribute('aria-pressed', 'true')

    await user.keyboard('{Escape}')
    expect(useKoharuStore.getState().readerBorderless).toBe(false)
  })

  it('shows original in single-page mode while awaiting translation and switches to translated on completion', async () => {
    const project: ProjectView = {
      name: 'Uramichi Fudousan',
      page: 'p1',
      pages: [
        { id: 'p1', size: { width: 800, height: 1200 }, background: null, texts: 3, translated: 0 },
      ],
      history: { current: 1, steps: ['inpaint'] },
      meta: { styles: {} },
      revisions: { p1: 'r1' },
    }
    queryClient.setQueryData(projectKey, project)
    useKoharuStore.setState({
      readerLayout: 'single',
      jobs: {
        '7': {
          id: 7,
          state: 'running',
          completed: 1,
          total: 2,
          haltedSteps: 0,
          stage: 'translate',
          page: 'p1',
          error: null,
          failed: [],
          failedStages: [],
          startedAt: Date.now(),
          endedAt: null,
          elapsedMs: null,
          pages: ['p1'],
          stages: ['inpaint', 'translate'],
          pageStages: { p1: ['inpaint', 'translate'] },
          active: {},
          stageStats: {},
          batches: [],
          pageStats: {
            p1: {
              page: 'p1',
              elapsedMs: 0,
              peakRamBytes: null,
              peakVramBytes: null,
              tokens: { input: 0, output: 0, cached: 0 },
              stages: {
                translate: {
                  state: 'running',
                  startedAt: Date.now(),
                  endedAt: null,
                  elapsedMs: 0,
                  queueWaitMs: 0,
                  inferenceMs: 0,
                  batchId: null,
                  tokens: null,
                  resources: null,
                  error: null,
                },
              },
            },
          },
          peakRamBytes: null,
          peakVramBytes: null,
          avgCpuPercent: null,
          tokens: { input: 0, output: 0, cached: 0 },
        },
      },
    })
    vi.spyOn(commands, 'setViewport').mockResolvedValue(null)
    const setOriginalSpy = vi.spyOn(commands, 'setOriginal').mockResolvedValue(null)
    vi.spyOn(commands, 'fitWidth').mockResolvedValue(null)
    vi.spyOn(commands, 'fit').mockResolvedValue(null)
    vi.spyOn(commands, 'show').mockResolvedValue(null)

    const view = render(
      <QueryClientProvider client={queryClient}>
        <Reader />
      </QueryClientProvider>,
    )

    await waitFor(() => expect(setOriginalSpy).toHaveBeenCalledWith(true))
    setOriginalSpy.mockClear()

    act(() => {
      useKoharuStore.setState((state) => ({
        jobs: {
          ...state.jobs,
          '7': {
            ...state.jobs['7'],
            pageStats: {
              ...state.jobs['7'].pageStats,
              p1: {
                ...state.jobs['7'].pageStats.p1,
                stages: {
                  ...state.jobs['7'].pageStats.p1.stages,
                  translate: {
                    ...state.jobs['7'].pageStats.p1.stages.translate!,
                    state: 'done',
                  },
                },
              },
            },
          },
        },
      }))
    })

    await waitFor(() => expect(setOriginalSpy).toHaveBeenCalledWith(false))
    view.unmount()
    useKoharuStore.setState({ readerLayout: 'continuous', jobs: {} })
  })
})

describe('HistoryWindow', () => {
  it('anchors at the bottom-right clear of the top-right processing dropdown', () => {
    seedProject()
    useKoharuStore.setState({ historyOpen: true })

    render(
      <QueryClientProvider client={queryClient}>
        <HistoryWindow />
      </QueryClientProvider>,
    )

    const panel = screen.getByTestId('history-window')
    expect(panel).toHaveClass('right-3', 'bottom-3')
    expect(panel).not.toHaveClass('top-3', 'top-7')
  })
})
