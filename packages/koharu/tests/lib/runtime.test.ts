import { act, render, screen, waitFor } from '@testing-library/react'
import { createElement, StrictMode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import Providers from '@/app/providers'
import { Reader } from '@/components/editor/Reader'
import { useExtensionChecker } from '@/components/start/ExtensionChecker'
import {
  clearPendingPageRevisions,
  projectKey,
  queryClient,
  usePageStory,
  useProject,
  useProjects,
  type ProjectView,
} from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import {
  commands,
  events,
  type Change,
  type Page,
  type PageSummary,
  type Preferences,
  type ProjectSummary,
} from '@koharu/ipc/protocol'

vi.mock('@tauri-apps/api/core', () => ({
  Channel: class {},
  invoke: vi.fn(),
}))

/** Each event's handlers, as the interface listened. */
const handlers = new Map<string, ((payload: unknown) => void)[]>()

/** Tells `payload` as the desktop would. */
function tell(name: keyof typeof events, payload: unknown): void {
  for (const handler of handlers.get(name) ?? []) handler(payload)
}

const preferences: Preferences = {
  pipeline: {},
  renderer: { styles: { antique: { Latn: { family: 'CCWildWords' } } } },
  agent: {},
  providers: {},
}

/** The desktop with `open` as its open project, empty. */
function desktop(open: () => string | null) {
  vi.spyOn(commands, 'getOpenProject').mockImplementation(async () => open())
  vi.spyOn(commands, 'getShownPage').mockResolvedValue(null)
  vi.spyOn(commands, 'query').mockImplementation(async (query) =>
    query.query === 'get_project'
      ? { id: 'project', version: '1', pages: [], meta: {} }
      : { steps: [], current: 0 },
  )
}

beforeEach(() => {
  clearPendingPageRevisions()
  handlers.clear()
  for (const name of Object.keys(events) as (keyof typeof events)[]) {
    vi.spyOn(events, name).mockImplementation(async (handler: (payload: never) => void) => {
      handlers.set(name, [...(handlers.get(name) ?? []), handler as (payload: unknown) => void])
      return () => undefined
    })
  }
  vi.spyOn(commands, 'listModels').mockResolvedValue([])
  vi.spyOn(commands, 'getPreferences').mockResolvedValue(preferences)
  vi.spyOn(commands, 'getPipelineEvents').mockResolvedValue([])
})

function ProjectProbe() {
  const project = useProject().data
  return createElement(
    'span',
    null,
    project === undefined ? 'Loading' : (project?.name ?? 'Closed'),
  )
}

describe('Tauri runtime', () => {
  it('reads the project that was open before the interface loaded', async () => {
    desktop(() => 'Book')
    const view = render(createElement(Providers, null, createElement(ProjectProbe)))

    expect(await screen.findByText('Book')).toBeInTheDocument()
    view.unmount()
  })

  it('listens once through Strict Mode effect replay', async () => {
    const runs = vi.spyOn(commands, 'getPipelineEvents').mockResolvedValue([])
    const view = render(
      createElement(StrictMode, null, createElement(Providers, null, createElement('div'))),
    )

    await waitFor(() => expect(runs).toHaveBeenCalledTimes(1))
    expect(handlers.get('pipeline')).toHaveLength(1)
    act(() => {
      tell('pipeline', { kind: 'queued', run: 1, steps: 4 })
      tell('pipeline', { kind: 'started', run: 1, page: 'page', stage: 'detect' })
    })

    await waitFor(() =>
      expect(useKoharuStore.getState().jobs[1]).toMatchObject({
        state: 'running',
        total: 4,
        stage: 'detect',
      }),
    )
    view.unmount()
  })

  it('applies the canvas and download events directly to the store', async () => {
    useKoharuStore.setState({ downloads: {} })
    const view = render(createElement(Providers, null, createElement('div')))
    await waitFor(() => expect(commands.getPipelineEvents).toHaveBeenCalledTimes(1))

    act(() => {
      tell('download', { id: 7, state: 'Running', name: 'model.bin', completed: 25, total: 100 })
      tell('camera', { zoom: 0.5, x: 12, y: 34 })
      tell('selection', ['layer'])
    })
    expect(useKoharuStore.getState().downloads[7]).toMatchObject({ completed: 25, total: 100 })
    expect(useKoharuStore.getState().camera).toEqual({ zoom: 0.5, x: 12, y: 34 })
    expect(useKoharuStore.getState().selectedLayers).toEqual(['layer'])
    view.unmount()
  })

  it('shows a project the desktop tells it opened', async () => {
    let open: string | null = null
    desktop(() => open)
    const view = render(createElement(Providers, null, createElement(ProjectProbe)))
    expect(await screen.findByText('Closed')).toBeInTheDocument()

    open = 'Book'
    act(() => tell('project', 'Book'))

    expect(await screen.findByText('Book')).toBeInTheDocument()
    view.unmount()
  })

  it('clears prior project pipeline jobs when switching to another project', async () => {
    let open: string | null = 'Draft'
    desktop(() => open)
    const view = render(createElement(Providers, null, createElement(ProjectProbe)))
    expect(await screen.findByText('Draft')).toBeInTheDocument()

    act(() => {
      tell('pipeline', { kind: 'queued', run: 3, steps: 2 })
      tell('pipeline', { kind: 'started', run: 3, page: 'p1', stage: 'detect' })
    })
    expect(useKoharuStore.getState().jobs['3']).toMatchObject({ state: 'running' })

    // Re-announcing the same project (e.g. after lagged changes) keeps its jobs.
    act(() => tell('project', 'Draft'))
    expect(useKoharuStore.getState().jobs['3']).toMatchObject({ state: 'running' })

    // Switching to another project clears the previous project's jobs.
    open = 'Completed'
    act(() => tell('project', 'Completed'))
    expect(await screen.findByText('Completed')).toBeInTheDocument()
    expect(useKoharuStore.getState().jobs).toEqual({})
    view.unmount()
  })

  it('renames the open project in place without resetting pipeline jobs or reading mode', async () => {
    let open: string | null = 'Draft'
    desktop(() => open)
    useKoharuStore.setState({ reading: true, projectReadingModes: { Draft: true } })
    const view = render(createElement(Providers, null, createElement(ProjectProbe)))
    expect(await screen.findByText('Draft')).toBeInTheDocument()

    act(() => {
      tell('pipeline', { kind: 'queued', run: 9, steps: 2 })
      tell('pipeline', { kind: 'started', run: 9, page: 'p1', stage: 'detect' })
    })
    expect(useKoharuStore.getState().jobs['9']).toMatchObject({ state: 'running' })

    open = 'Final'
    act(() => tell('projectRenamed', 'Final'))

    expect(await screen.findByText('Final')).toBeInTheDocument()
    expect(useKoharuStore.getState().jobs['9']).toMatchObject({ state: 'running' })
    expect(useKoharuStore.getState().projectReadingModes.Final).toBe(true)
    expect(useKoharuStore.getState().projectReadingModes.Draft).toBeUndefined()
    useKoharuStore.setState({ reading: false, projectReadingModes: {} })
    view.unmount()
  })

  it("drops a page's first Story read that started before a change named the page", async () => {
    desktop(() => 'Book')
    const page = (width: number): Page => ({
      id: 'a',
      size: { width, height: 100 },
      background: null,
      layers: [],
    })
    const stale = Promise.withResolvers<Page>()
    let reads = 0
    vi.mocked(commands.query).mockImplementation(async (request) => {
      if (request.query === 'get_page') return ++reads === 1 ? stale.promise : page(150)
      if (request.query === 'get_story') return []
      if (request.query === 'get_project') return { id: 'book', version: '1', meta: {}, pages: [] }
      return { current: 0, steps: [] }
    })
    function Probe() {
      return createElement('span', null, usePageStory('a').data?.page.size.width ?? 'Loading')
    }
    const view = render(createElement(Providers, null, createElement(Probe)))
    await waitFor(() => expect(reads).toBe(1))

    act(() =>
      tell('change', {
        revision: '2',
        created: [],
        layers: [],
        history: { current: 1, steps: ['resize'] },
        pages: { added: [], changed: ['a'], removed: [], reordered: false },
      } satisfies Change),
    )
    expect(await screen.findByText('150')).toBeInTheDocument()
    await act(async () => stale.resolve(page(100)))

    expect(screen.getByText('150')).toBeInTheDocument()
    expect(reads).toBe(2)
    view.unmount()
  })

  it('keeps selection on the replacement active page when deleting the shown page', async () => {
    desktop(() => 'Book')
    const view = render(createElement(Providers, null, createElement(ProjectProbe)))
    expect(await screen.findByText('Book')).toBeInTheDocument()

    queryClient.setQueryData(projectKey, {
      name: 'Book',
      page: 'p2',
      pages: [
        { id: 'p1', size: { width: 100, height: 100 }, texts: 0, translated: 0, stages: [] },
        { id: 'p2', size: { width: 100, height: 100 }, texts: 0, translated: 0, stages: [] },
        { id: 'p3', size: { width: 100, height: 100 }, texts: 0, translated: 0, stages: [] },
      ],
      history: { steps: [], current: 0 },
      meta: {},
      revisions: {},
    })
    useKoharuStore.setState({ selectedPages: ['p2'], selectedLayers: ['layer-1'] })

    act(() => {
      tell('page', 'p3')
      tell('change', {
        revision: '2',
        created: [],
        layers: [],
        history: { current: 1, steps: ['remove_pages'] },
        pages: { added: [], changed: [], removed: ['p2'], reordered: false },
      } satisfies Change)
    })

    expect(useKoharuStore.getState().selectedPages).toEqual(['p3'])
    expect(useKoharuStore.getState().selectedLayers).toEqual([])
    view.unmount()
  })

  it('refreshes the mounted projects list when the desktop announces a projects change', async () => {
    const summary = (name: string): ProjectSummary => ({
      name,
      modifiedMs: Date.now(),
      pages: 0,
      processedPages: 0,
      completedPages: 0,
      totalTexts: 0,
      translatedTexts: 0,
      exported: false,
      exportedAtMs: null,
    })
    let items: ProjectSummary[] = [summary('Existing')]
    const listProjects = vi.spyOn(commands, 'listProjects').mockImplementation(async () => items)
    function ProjectsProbe() {
      const projects = useProjects().data ?? []
      return createElement('span', null, projects.map((project) => project.name).join(', '))
    }
    useKoharuStore.setState({ initialized: true })
    const view = render(createElement(Providers, null, createElement(ProjectsProbe)))
    expect(await screen.findByText('Existing')).toBeInTheDocument()
    await waitFor(() => expect(commands.getPipelineEvents).toHaveBeenCalledTimes(1))

    items = [summary('Sent From AnymeX'), summary('Existing')]
    act(() => tell('projects', null))

    expect(await screen.findByText('Sent From AnymeX, Existing')).toBeInTheDocument()
    expect(listProjects).toHaveBeenCalledTimes(2)
    view.unmount()
  })

  it('rechecks extensions when Better AnymeX updates local extension JARs', async () => {
    const emptyReport = {
      checkedAt: '2026-12-22T00:00:00Z',
      anymexDetected: true,
      anymexExtensionsDir: '/tmp/Aniyomi',
      sourceErrors: [],
      curatedResults: [],
      updates: [],
      missingInstallable: [],
      removed: [],
      mirrorResults: [],
      unlisted: [],
      builtinStatus: {
        pinnedRev: 'abc1234',
        latestRev: 'abc1234',
        latestDate: null,
        latestMessage: null,
        behindCount: 0,
        canUpdateLocalWorkspace: false,
        builtinSites: [],
        recentCommits: [],
      },
      totalCuratedSites: 0,
      totalMirrors: 0,
      installedCuratedCount: 0,
      missingExtensionCount: 0,
      newSinceLastSnapshotCount: 0,
    }
    vi.spyOn(commands, 'getExtensionCheckerHistory').mockResolvedValue([])
    const checkExtensions = vi.spyOn(commands, 'checkExtensions').mockResolvedValue({
      report: emptyReport,
      history: [],
    })
    useExtensionChecker.setState({
      dialogOpen: true,
      report: emptyReport,
      checking: false,
      pendingExternalSync: true,
      actionBanner: "Sent 'update' to Better AnymeX",
    })

    const view = render(createElement(Providers, null, createElement('div')))
    await waitFor(() => expect(commands.getPipelineEvents).toHaveBeenCalledTimes(1))
    expect(checkExtensions).not.toHaveBeenCalled()

    act(() => tell('anymexExtensions', null))

    await waitFor(() => expect(checkExtensions).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(useExtensionChecker.getState().actionBanner).toBeNull())
    expect(useExtensionChecker.getState().pendingExternalSync).toBe(false)
    useExtensionChecker.setState({
      dialogOpen: false,
      report: null,
      checking: false,
      pendingExternalSync: false,
      queuedRecheck: false,
      actionBanner: null,
    })
    view.unmount()
  })

  it('dynamically switches a visible Read mode page from original to translated as pipeline translation finishes', async () => {
    const pages: PageSummary[] = [
      {
        id: 'p1',
        size: { width: 800, height: 1200 },
        background: { file: 'bg1', visible: true, region: null },
        texts: 2,
        translated: 2,
      },
      {
        id: 'p2',
        size: { width: 800, height: 1200 },
        background: { file: 'bg2', visible: true, region: null },
        texts: 3,
        translated: 0,
      },
    ]
    vi.spyOn(commands, 'getOpenProject').mockResolvedValue('Manga')
    vi.spyOn(commands, 'getShownPage').mockResolvedValue('p1')
    vi.spyOn(commands, 'query').mockImplementation(async (request) =>
      request.query === 'get_project'
        ? { id: 'manga', version: '1', pages: pages.map((page) => ({ ...page })), meta: {} }
        : { steps: [], current: 0 },
    )
    vi.spyOn(commands, 'setViewport').mockResolvedValue(null)
    vi.spyOn(commands, 'setOriginal').mockResolvedValue(null)
    vi.spyOn(commands, 'show').mockResolvedValue(null)
    const imageSpy = vi
      .spyOn(commands, 'getPageImage')
      .mockResolvedValue(new Uint8Array([0xff, 0xd8, 0xff]).buffer)
    useKoharuStore.setState({ reading: true, readerLayout: 'continuous', jobs: {} })

    const view = render(createElement(Providers, null, createElement(Reader)))
    await waitFor(() => expect(imageSpy).toHaveBeenCalledWith('p2', false, expect.any(Number)))
    imageSpy.mockClear()

    // Pipeline starts translating p2 and p3 while p1 remains the shown page.
    act(() => {
      tell('pipeline', {
        kind: 'queued',
        run: 42,
        steps: 4,
        pages: ['p2', 'p3'],
        stages: ['inpaint', 'translate'],
        page_stages: { p2: ['inpaint', 'translate'], p3: ['inpaint', 'translate'] },
      })
    })
    // While p2 awaits translation, Read mode shows its original scan rather than blank bubbles.
    await waitFor(() => expect(imageSpy).toHaveBeenCalledWith('p2', true, expect.any(Number)))
    imageSpy.mockClear()

    // Inpaint commits on p2 while translate is still pending: no blank-bubble re-render happens.
    act(() => {
      tell('change', {
        revision: 'rev-inpaint',
        created: [],
        layers: [],
        history: { current: 1, steps: ['inpaint'] },
        pages: { added: [], changed: ['p2'], removed: [], reordered: false },
      } satisfies Change)
    })
    expect(imageSpy).not.toHaveBeenCalledWith('p2', false, expect.any(Number))

    // Translate commits on p2 while the pipeline is still running for p3.
    pages[1] = { ...pages[1], translated: 3 }
    act(() => {
      tell('change', {
        revision: 'rev-translate',
        created: [],
        layers: [],
        history: { current: 2, steps: ['inpaint', 'translate'] },
        pages: { added: [], changed: ['p2'], removed: [], reordered: false },
      } satisfies Change)
      tell('pipeline', {
        kind: 'finished',
        run: 42,
        page: 'p2',
        stage: 'translate',
        skipped: false,
      })
    })

    // Revision is preserved (never dropped) and Read mode dynamically fetches the translated page.
    await waitFor(() => expect(imageSpy).toHaveBeenCalledWith('p2', false, expect.any(Number)))
    const project = queryClient.getQueryData<ProjectView | null>(projectKey)
    expect(project?.revisions.p2).toBe('rev-translate')

    useKoharuStore.setState({ reading: false, jobs: {} })
    view.unmount()
  })

  it('preserves background page revisions across a running pipeline and flushes them on end', async () => {
    vi.spyOn(commands, 'getOpenProject').mockResolvedValue('Manga')
    vi.spyOn(commands, 'getShownPage').mockResolvedValue('p1')
    vi.spyOn(commands, 'query').mockImplementation(async (request) =>
      request.query === 'get_project'
        ? {
            id: 'manga',
            version: '1',
            pages: [
              {
                id: 'p1',
                size: { width: 800, height: 1200 },
                background: null,
                texts: 1,
                translated: 1,
              },
              {
                id: 'p86',
                size: { width: 800, height: 1200 },
                background: null,
                texts: 7,
                translated: 7,
              },
            ],
            meta: {},
          }
        : { steps: ['translate'], current: 1 },
    )
    const view = render(createElement(Providers, null, createElement(ProjectProbe)))
    expect(await screen.findByText('Manga')).toBeInTheDocument()

    act(() => {
      tell('pipeline', {
        kind: 'queued',
        run: 99,
        steps: 1,
        pages: ['p86'],
        stages: ['translate'],
        page_stages: { p86: ['translate'] },
      })
      tell('change', {
        revision: 'rev-86-translated',
        created: [],
        layers: [],
        history: { current: 1, steps: ['translate'] },
        pages: { added: [], changed: ['p86'], removed: [], reordered: false },
      } satisfies Change)
      tell('pipeline', {
        kind: 'ended',
        run: 99,
        outcome: { kind: 'done' },
      })
    })

    await waitFor(() =>
      expect(queryClient.getQueryData<ProjectView | null>(projectKey)?.revisions.p86).toBe(
        'rev-86-translated',
      ),
    )
    useKoharuStore.setState({ jobs: {} })
    view.unmount()
  })
})
