import { QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render as testingRender, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { StrictMode, type ReactNode } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { TitleBar } from '@/components/app/TitleBar'
import { useUpdater } from '@/components/app/Updater'
import { WindowControls } from '@/components/app/WindowChrome'
import { InferenceControl } from '@/components/editor/InferenceControl'
import { modelsKey, preferencesKey, projectKey, queryClient } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { commands } from '@koharu/ipc/protocol'
import { TooltipProvider } from '@koharu/ui/components/tooltip'

const nativeWindow = vi.hoisted(() => ({
  close: vi.fn(async () => undefined),
  isMaximized: vi.fn(async () => false),
  listen: vi.fn(async () => () => undefined),
  minimize: vi.fn(async () => undefined),
  onResized: vi.fn(async () => () => undefined),
  startResizeDragging: vi.fn(async () => undefined),
  toggleMaximize: vi.fn(async () => undefined),
}))
const nativeOpenUrl = vi.hoisted(() => vi.fn(async () => undefined))
const nativeGetVersion = vi.hoisted(() => vi.fn(async () => '0.62.0'))

vi.mock('@tauri-apps/api/window', () => ({ getCurrentWindow: () => nativeWindow }))
vi.mock('@tauri-apps/api/app', () => ({ getVersion: nativeGetVersion }))
vi.mock('@tauri-apps/plugin-opener', () => ({ openUrl: nativeOpenUrl }))

function render(ui: ReactNode) {
  return testingRender(<QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>)
}

describe('window chrome', () => {
  it('registers one native resize listener in React strict mode', async () => {
    const unlisten = vi.fn()
    nativeWindow.onResized.mockClear()
    nativeWindow.onResized.mockResolvedValueOnce(unlisten)

    const view = render(
      <StrictMode>
        <WindowControls />
      </StrictMode>,
    )

    await waitFor(() => expect(nativeWindow.onResized).toHaveBeenCalledTimes(1))
    view.unmount()
    await waitFor(() => expect(unlisten).toHaveBeenCalledTimes(1))
  })

  it('starts native resize dragging from every frameless window edge', () => {
    nativeWindow.startResizeDragging.mockClear()
    const view = render(<WindowControls />)
    const directions = [
      'North',
      'South',
      'East',
      'West',
      'NorthEast',
      'NorthWest',
      'SouthEast',
      'SouthWest',
    ]

    for (const direction of directions) {
      fireEvent.pointerDown(
        view.container.querySelector(`[data-window-resize-handle="${direction}"]`)!,
        { button: 0 },
      )
    }

    expect(nativeWindow.startResizeDragging.mock.calls).toEqual(
      directions.map((direction) => [direction]),
    )
  })

  it('removes resize handles while the window is maximized', async () => {
    nativeWindow.isMaximized.mockResolvedValueOnce(true)
    const view = render(<WindowControls />)

    await waitFor(() =>
      expect(view.container.querySelector('[data-window-resize-handle]')).not.toBeInTheDocument(),
    )
  })

  it('opens community links through the Tauri opener plugin', async () => {
    nativeOpenUrl.mockClear()
    const user = userEvent.setup()
    render(<TitleBar />)

    await user.click(screen.getByRole('menuitem', { name: 'Help' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Discord' }))
    expect(nativeOpenUrl).toHaveBeenLastCalledWith('https://discord.gg/mHvHkxGnUY')

    await user.click(screen.getByRole('menuitem', { name: 'Help' }))
    fireEvent.click(await screen.findByRole('menuitem', { name: 'GitHub' }))
    expect(nativeOpenUrl).toHaveBeenLastCalledWith('https://github.com/koharu-rs/koharu')
  })

  it('shows the current version, build commit metadata, and author in About', async () => {
    vi.spyOn(commands, 'getBuildInfo').mockResolvedValue({
      version: '0.62.0',
      commit: 'c128141c8010aed53a5bf419ad262f71328db2bd',
      shortCommit: 'c128141',
      branch: 'better-koharu',
      commitDate: '2026-12-07T09:12:12+08:00',
      commitMessage: 'feat(ui): add QoL features',
      upstreamBaseCommit: 'd72fc4d71d12d7cb9663a49bbac49522e3942d5a',
      dirty: false,
      target: 'darwin-aarch64-app',
      bundleType: 'app',
      canInstallInApp: true,
      isDev: true,
      workspaceDir: null,
      hasLocalGit: false,
      localCommit: null,
      localShortCommit: null,
      localBranch: null,
      localUpstreamBaseCommit: null,
      localDirty: false,
      localAheadOfBuild: false,
    })
    const user = userEvent.setup()
    render(<TitleBar />)

    await user.click(screen.getByRole('menuitem', { name: 'Help' }))
    await user.click(await screen.findByRole('menuitem', { name: 'About' }))

    expect(await screen.findByRole('heading', { name: 'Koharu' })).toBeInTheDocument()
    expect(await screen.findByText('0.62.0')).toBeInTheDocument()
    expect(await screen.findByText('better-koharu')).toBeInTheDocument()
    expect(screen.getByText('c128141')).toBeInTheDocument()
    expect(screen.getByText('d72fc4d')).toBeInTheDocument()
    expect(screen.getByText('Mayo Takanashi')).toBeInTheDocument()
    expect(nativeGetVersion).toHaveBeenCalledTimes(1)

    await user.click(screen.getByRole('button', { name: 'Version History' }))
    expect(useUpdater.getState().historyOpen).toBe(true)
  })

  it('opens Output and Batching views in InferenceControl when translator config is omitted', async () => {
    const user = userEvent.setup()
    queryClient.setQueryData(preferencesKey, {
      pipeline: {},
      renderer: {},
      agent: { model: null, reasoning: null },
      providers: {},
    })
    queryClient.setQueryData(modelsKey, [])
    vi.spyOn(commands, 'listModels').mockResolvedValue([])

    render(
      <TooltipProvider>
        <InferenceControl disabled={false} onRun={vi.fn()} />
      </TooltipProvider>,
    )

    await user.click(screen.getByRole('button', { name: 'Processing settings' }))
    await user.click(await screen.findByRole('button', { name: /Output/i }))
    expect(await screen.findByRole('button', { name: 'Back' })).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: 'Back' }))
    await user.click(await screen.findByRole('button', { name: /Batching/i }))
    expect(await screen.findByRole('button', { name: 'Back' })).toBeInTheDocument()
    expect(screen.getByText('Single page')).toBeInTheDocument()
  })

  it('auto-hides TitleBar and native window controls during borderless reading and reveals at top edge', async () => {
    const controlsSpy = vi.spyOn(commands, 'setWindowControlsVisible').mockResolvedValue(null)
    queryClient.setQueryData(projectKey, {
      name: 'Book',
      page: 'p1',
      pages: [
        { id: 'p1', size: { width: 100, height: 100 }, background: null, texts: 0, translated: 0 },
      ],
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    useKoharuStore.setState({ reading: true, readerBorderless: true, settingsOpen: false })

    const view = render(<TitleBar />)
    const header = view.container.querySelector('header')!
    expect(header).toHaveAttribute('data-borderless', 'true')
    expect(header).toHaveAttribute('data-visible', 'false')
    await waitFor(() => expect(controlsSpy).toHaveBeenLastCalledWith(false))

    fireEvent.pointerMove(window, { clientY: 6 })
    expect(header).toHaveAttribute('data-visible', 'true')
    await waitFor(() => expect(controlsSpy).toHaveBeenLastCalledWith(true))

    fireEvent.pointerMove(window, { clientY: 120 })
    expect(header).toHaveAttribute('data-visible', 'false')
    await waitFor(() => expect(controlsSpy).toHaveBeenLastCalledWith(false))

    view.unmount()
    await waitFor(() => expect(controlsSpy).toHaveBeenLastCalledWith(true))
    useKoharuStore.setState({ reading: false, readerBorderless: false })
  })

  it('edits the open project title inline on double click and keeps borderless TitleBar visible while editing', async () => {
    const user = userEvent.setup()
    const renameSpy = vi.spyOn(commands, 'renameProject').mockResolvedValue(null)
    vi.spyOn(commands, 'setWindowControlsVisible').mockResolvedValue(null)
    queryClient.setQueryData(projectKey, {
      name: 'Original Title',
      page: 'p1',
      pages: [
        { id: 'p1', size: { width: 100, height: 100 }, background: null, texts: 0, translated: 0 },
      ],
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    useKoharuStore.setState({
      reading: true,
      readerBorderless: true,
      settingsOpen: false,
      projectReadingModes: { 'Original Title': true },
    })

    const view = render(<TitleBar />)
    const header = view.container.querySelector('header')!

    fireEvent.pointerMove(window, { clientY: 6 })
    expect(header).toHaveAttribute('data-visible', 'true')

    const title = screen.getByTestId('titlebar-project-title')
    expect(title).toHaveAttribute('data-tauri-drag-region', 'false')

    await user.dblClick(title)
    const input = screen.getByRole('textbox', { name: 'Rename project' })
    expect(input).toHaveValue('Original Title')
    expect(input).toHaveAttribute('data-tauri-drag-region', 'false')

    // Moving pointer away while editing must keep the borderless TitleBar visible.
    fireEvent.pointerMove(window, { clientY: 160 })
    expect(header).toHaveAttribute('data-visible', 'true')

    // Escape cancels without invoking renameProject.
    await user.clear(input)
    await user.type(input, 'Discarded{Escape}')
    expect(renameSpy).not.toHaveBeenCalled()
    expect(screen.getByTestId('titlebar-project-title')).toHaveTextContent('Original Title')

    // Double-click again and press Enter to rename in place.
    fireEvent.pointerMove(window, { clientY: 6 })
    await user.dblClick(screen.getByTestId('titlebar-project-title'))
    const renameInput = screen.getByRole('textbox', { name: 'Rename project' })
    await user.clear(renameInput)
    await user.type(renameInput, 'Renamed Title{Enter}')

    await waitFor(() => expect(renameSpy).toHaveBeenCalledWith('Original Title', 'Renamed Title'))
    await waitFor(() =>
      expect(screen.getByTestId('titlebar-project-title')).toHaveTextContent('Renamed Title'),
    )
    expect(useKoharuStore.getState().projectReadingModes['Renamed Title']).toBe(true)
    expect(useKoharuStore.getState().projectReadingModes['Original Title']).toBeUndefined()

    view.unmount()
    useKoharuStore.setState({ reading: false, readerBorderless: false, projectReadingModes: {} })
  })
})
