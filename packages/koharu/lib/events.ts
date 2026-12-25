'use client'

import { handleAnymexExtensionsChanged } from '@/components/start/ExtensionChecker'
import {
  commands,
  events,
  type Change,
  type Loading,
  type PageId,
  type PipelineEvent,
} from '@koharu/ipc/protocol'
import { toast } from '@koharu/ui/components/toast'

import { useConversation } from './agent'
import { toHex } from './color'
import { useGallery } from './gallery'
import i18n from './i18n'
import {
  clearPendingPageRevisions,
  deletedProjectsKey,
  displayHdrKey,
  flushPendingPageRevisions,
  pageKey,
  pagesKey,
  projectKey,
  projectsKey,
  queryClient,
  readerImageKey,
  recordPendingPageRevisions,
  refresh,
  send,
  showError,
  systemGlassKey,
  thumbnailKey,
  type ProjectView,
} from './queries'
import { altLabel } from './shortcuts'
import {
  receiveCanvasSelection,
  receiveDownload,
  receivePickedColor,
  receivePipelineBatch,
  receiveResources,
  receiveRuns,
  useKoharuStore,
} from './store'

/** Coalesces rapid non-terminal pipeline progress events (`started`, `finished`,
 * `batch_started`, `batch_finished`) into one React/CEF update per window while
 * flushing run lifecycle and error events immediately. */
const PIPELINE_COALESCE_MS = 150
let pendingPipelineEvents: PipelineEvent[] = []
let pendingPipelineTimer: ReturnType<typeof setTimeout> | null = null

function hasActiveReaderPage(pages: readonly PageId[]): boolean {
  if (pages.length === 0) return false
  return (
    queryClient.getQueryCache().findAll({
      queryKey: readerImageKey,
      type: 'active',
      predicate: ({ queryKey }) => pages.includes(queryKey[1] as PageId),
    }).length > 0
  )
}

function flushPipelineEvents(): void {
  if (pendingPipelineTimer !== null) {
    clearTimeout(pendingPipelineTimer)
    pendingPipelineTimer = null
  }
  if (pendingPipelineEvents.length === 0) return
  const batch = pendingPipelineEvents
  pendingPipelineEvents = []
  const translatedPages: PageId[] = []
  let ended = false
  for (const event of batch) {
    if (event.kind === 'finished' && event.stage === 'translate') {
      translatedPages.push(event.page)
    } else if (event.kind === 'ended') {
      ended = true
    }
  }
  // Drop stale inactive pre-translation renders before `awaitingTranslation`
  // flips off, so a reader page switching from original -> translated never
  // hits a pre-translation cache entry if `events.change` arrives moments later.
  if (translatedPages.length > 0) {
    queryClient.removeQueries({
      queryKey: readerImageKey,
      type: 'inactive',
      predicate: ({ queryKey }) =>
        queryKey[3] === false && translatedPages.includes(queryKey[1] as PageId),
    })
  }
  receivePipelineBatch(batch)
  if (ended) {
    flushPendingPageRevisions()
    refreshProjectNow()
  }
}

function clearPendingPipelineEvents(): void {
  if (pendingPipelineTimer !== null) {
    clearTimeout(pendingPipelineTimer)
    pendingPipelineTimer = null
  }
  pendingPipelineEvents = []
}

function receivePipelineEvent(event: PipelineEvent): void {
  pendingPipelineEvents.push(event)
  const immediate =
    event.kind === 'queued' ||
    event.kind === 'ended' ||
    event.kind === 'failed' ||
    event.kind === 'stage_failed' ||
    event.kind === 'stage_retried' ||
    event.kind === 'stage_retrying'
  if (immediate) {
    flushPipelineEvents()
    return
  }
  if (pendingPipelineTimer === null) {
    pendingPipelineTimer = setTimeout(flushPipelineEvents, PIPELINE_COALESCE_MS)
  }
}

/** Hears what the desktop tells for the interface's life, while `active` holds, which it doesn't
 * while React replays an effect: listening first, then reading the runs so far, so nothing told
 * while they load is missed. */
export function hear(active: () => boolean): Promise<void> {
  const listen = <T>(
    event: (handler: (payload: T) => void) => Promise<unknown>,
    receive: (payload: T) => void,
  ) =>
    event((payload) => {
      if (active()) receive(payload)
    })

  return Promise.all([
    listen(events.change, receiveChange),
    listen(events.project, receiveProject),
    listen(events.projectRenamed, receiveProjectRenamed),
    listen(events.projects, receiveProjects),
    listen(events.anymexExtensions, handleAnymexExtensionsChanged),
    listen(events.page, receivePage),
    listen(events.selection, receiveCanvasSelection),
    listen(events.camera, (camera) => useKoharuStore.setState({ camera })),
    listen(events.selectionBounds, (selectionBounds) =>
      useKoharuStore.setState({ selectionBounds }),
    ),
    listen(events.fitScale, (fitScale) => useKoharuStore.setState({ fitScale })),
    listen(events.area, (area) => useKoharuStore.setState({ area })),
    listen(events.typing, (typing) => useKoharuStore.setState({ typing })),
    listen(events.color, (color) => receivePickedColor(toHex(color))),
    listen(events.brushDiameter, (diameter) => {
      const store = useKoharuStore.getState()
      store.setBrush({ ...store.brush, diameter })
    }),
    listen(events.tool, (tool) => useKoharuStore.getState().setTool(tool)),
    listen(events.notice, (notice) =>
      toast.add({ type: 'info', title: i18n.t(`canvas.notice.${notice}`, { alt: altLabel }) }),
    ),
    listen(events.pipeline, receivePipelineEvent),
    listen(events.download, receiveDownload),
    listen(events.chapter, receiveChapter),
    listen(events.stepPage, receiveStepPage),
    listen(events.resources, receiveResources),
    listen(events.systemGlass, (glass) => queryClient.setQueryData(systemGlassKey, glass)),
    listen(events.displayHdr, (hdr) => queryClient.setQueryData(displayHdrKey, hdr)),
  ])
    .then(() =>
      Promise.all([commands.getPipelineEvents(), commands.getSystemResources().catch(() => null)]),
    )
    .then(([runs, resources]) => {
      if (!active()) return
      receiveRuns(runs)
      if (resources) receiveResources(resources)
    })
}

/** Continuous edge scroll in Edit mode asked to step to the next (`1`) or previous (`-1`) page. */
function receiveStepPage(delta: number): void {
  const store = useKoharuStore.getState()
  if (store.reading || store.settingsOpen || !store.editScrollPages) return
  const project = queryClient.getQueryData<ProjectView | null>(projectKey)
  const pages = project?.pages ?? []
  if (pages.length === 0 || !project?.page) return
  const index = pages.findIndex((candidate) => candidate.id === project.page)
  const next = pages[index + delta]
  if (!next || next.id === project.page) return
  store.selectPages([next.id])
  store.selectLayers([])
  send(commands.show, next.id, null)
}

/** An extension's chapter loading into the open project went further, or failed. */
function receiveChapter(loading: Loading): void {
  useKoharuStore.setState({ loading })
  if (loading.error) showError(i18n.t('reader.loadFailed'), loading.error)
}

/** Coalesces rapid background `projectKey` refetches (e.g. a multi-page pipeline
 * committing pages continuously) into fewer IPC round-trips. */
const PROJECT_REFRESH_DEBOUNCE_MS = 250
const PROJECT_REFRESH_BUSY_DEBOUNCE_MS = 500
let pendingProjectRefresh: ReturnType<typeof setTimeout> | null = null
let projectRefreshInFlight = false
let projectRefreshQueued = false

function clearPendingProjectRefresh(): void {
  if (pendingProjectRefresh !== null) {
    clearTimeout(pendingProjectRefresh)
    pendingProjectRefresh = null
  }
  projectRefreshQueued = false
}

function refreshProjectNow(): void {
  if (pendingProjectRefresh !== null) {
    clearTimeout(pendingProjectRefresh)
    pendingProjectRefresh = null
  }
  if (projectRefreshInFlight) {
    projectRefreshQueued = true
    return
  }
  projectRefreshQueued = false
  projectRefreshInFlight = true
  void refresh(projectKey)
    .catch(() => undefined)
    .finally(() => {
      projectRefreshInFlight = false
      if (projectRefreshQueued) {
        projectRefreshQueued = false
        scheduleProjectRefresh()
      }
    })
}

function scheduleProjectRefresh(): void {
  if (pendingProjectRefresh !== null) return
  if (projectRefreshInFlight) {
    projectRefreshQueued = true
    return
  }
  const busy = Object.values(useKoharuStore.getState().jobs).some((job) => job.state === 'running')
  const delay = busy ? PROJECT_REFRESH_BUSY_DEBOUNCE_MS : PROJECT_REFRESH_DEBOUNCE_MS
  pendingProjectRefresh = setTimeout(() => {
    pendingProjectRefresh = null
    projectRefreshInFlight = true
    void refresh(projectKey)
      .catch(() => undefined)
      .finally(() => {
        projectRefreshInFlight = false
        if (projectRefreshQueued) {
          projectRefreshQueued = false
          scheduleProjectRefresh()
        }
      })
  }, delay)
}

/** The managed projects folder changed on disk or in another window. */
function receiveProjects(): void {
  void refresh(projectsKey, deletedProjectsKey).catch(() => undefined)
}

/** The open project was renamed in place without closing or resetting its session. */
function receiveProjectRenamed(name: string): void {
  const previous = queryClient.getQueryData<ProjectView | null>(projectKey)
  const store = useKoharuStore.getState()
  if (previous && previous.name !== name) {
    store.renameProjectReadingMode(previous.name, name)
    if (store.reading && !(name in useKoharuStore.getState().projectReadingModes)) {
      store.setProjectReadingMode(name, true)
    }
    useGallery.getState().renameReading(previous.name, name)
  }
  queryClient.setQueryData<ProjectView | null>(projectKey, (project) =>
    project ? { ...project, name } : project,
  )
  void refresh(projectsKey).catch(() => undefined)
}

/** Another project opened, or the open one closed: its selection and its conversation start empty,
 * and no thumbnail is kept, since its pages' revisions aren't. A project told again, after changes
 * the interface missed, is read again, its thumbnails and the pages Story lists too, and its pages'
 * selection starts again from the page shown, as those changes may have taken selected pages away. */
function receiveProject(name: string | null): void {
  clearPendingProjectRefresh()
  clearPendingPipelineEvents()
  const previous = queryClient.getQueryData<ProjectView | null>(projectKey)
  const store = useKoharuStore.getState()
  store.selectPages([])
  if (previous?.name !== name) {
    clearPendingPageRevisions()
    store.selectLayers([])
    useConversation.setState(useConversation.getInitialState())
    // A chapter load and pipeline runs belong only to the open project.
    useKoharuStore.setState({ loading: null, jobs: {} })
    queryClient.removeQueries({ queryKey: thumbnailKey })
    queryClient.removeQueries({ queryKey: readerImageKey })
  }
  if (name === null) {
    queryClient.setQueryData(projectKey, null)
    queryClient.setQueryData(pageKey, null)
  } else {
    void refresh(projectKey, pageKey, pagesKey, thumbnailKey, readerImageKey).catch(() => undefined)
  }
}

/** The page the canvas shows. The project is read again too: a read already under way, which a
 * change starts, answers the page shown before, and would land over this one. */
function receivePage(page: PageId | null): void {
  const previous = queryClient.getQueryData<ProjectView | null>(projectKey)?.page ?? null
  queryClient.setQueryData<ProjectView | null>(projectKey, (project) =>
    project ? { ...project, page } : project,
  )
  const { selectedPages, selectPages, selectLayers } = useKoharuStore.getState()
  if (previous !== page) selectLayers([])
  if (
    page !== null &&
    (selectedPages.length === 0 || (selectedPages.length === 1 && selectedPages[0] === previous))
  ) {
    selectPages([page])
  }
  void refresh(projectKey, pageKey).catch(() => undefined)
}

/** An edit, undo, or redo, from whichever writer: the pages it took away leave the selection, and
 * the project and its shown page are read again, and so are the pages it names that Story lists.
 * The scene names every page whose layers, pixels, or styles changed. */
function receiveChange(change: Change): void {
  const { selectedPages, selectPages, selectLayers } = useKoharuStore.getState()
  const currentProject = queryClient.getQueryData<ProjectView | null>(projectKey)
  const shownPage = currentProject?.page ?? null
  const kept = selectedPages.filter((page) => !change.pages.removed.includes(page))
  if (kept.length < selectedPages.length) {
    selectPages(
      kept.length > 0
        ? kept
        : shownPage !== null && !change.pages.removed.includes(shownPage)
          ? [shownPage]
          : [],
    )
  }
  if (shownPage !== null && change.pages.removed.includes(shownPage)) {
    selectLayers([])
  }
  const named = [...change.pages.added, ...change.pages.changed]
  const structural =
    change.pages.added.length > 0 || change.pages.removed.length > 0 || change.pages.reordered
  const affectsShownPage = structural || (shownPage !== null && named.includes(shownPage))
  const affectsActiveReaderPage = hasActiveReaderPage(named)
  const pipelineBusy = Object.values(useKoharuStore.getState().jobs).some(
    (job) => job.state === 'running',
  )
  // Always record every changed page's revision before evicting stale inactive
  // caches so coalesced background pipeline refreshes never drop a revision.
  recordPendingPageRevisions(named, change.pages.removed, change.revision, change.history)
  // Undo and redo bring a revision back, but not always its thumbnail: the desktop draws the page
  // as it is when the read gets there, which can be after a later change. Evict inactive caches
  // before flushing revisions so reverting to an earlier revision refetches cleanly.
  queryClient.removeQueries({
    queryKey: thumbnailKey,
    type: 'inactive',
    predicate: ({ queryKey }) => named.includes(queryKey[1] as PageId),
  })
  queryClient.removeQueries({
    queryKey: readerImageKey,
    type: 'inactive',
    predicate: ({ queryKey }) => named.includes(queryKey[1] as PageId),
  })
  // While a multi-page pipeline is actively committing off-screen pages, avoid
  // mutating `projectKey` synchronously on every intermediate stage write
  // (Detect/Recognize/Inpaint/Translate), which would re-render all `useProject()`
  // consumers and trigger redundant GPU thumbnail renders. `scheduleProjectRefresh()`
  // merges all buffered revisions within 500ms (and immediately on run end), while
  // the shown page and any page mounted in Read mode update immediately.
  if (affectsShownPage || affectsActiveReaderPage || !pipelineBusy) {
    flushPendingPageRevisions()
  }
  // A page's first read still under way may answer from before the change, and a refetch would
  // join it rather than start again, so it's dropped first.
  const stories = named.map((page) => [...pagesKey, page])
  for (const queryKey of stories) void queryClient.cancelQueries({ queryKey, exact: true })
  if (affectsShownPage) {
    clearPendingProjectRefresh()
    void refresh(projectKey, pageKey, ...stories).catch(() => undefined)
  } else {
    scheduleProjectRefresh()
    if (stories.length > 0) void refresh(...stories).catch(() => undefined)
  }
}
