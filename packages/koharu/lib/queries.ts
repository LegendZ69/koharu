'use client'

import {
  MutationCache,
  MutationObserver,
  QueryCache,
  QueryClient,
  type QueryKey,
  queryOptions,
  useIsMutating,
  useMutation,
  useQuery,
} from '@tanstack/react-query'
import type { ParseKeys } from 'i18next'
import { useDebouncedCallback } from 'use-debounce'

import {
  commands,
  type DeletedProject,
  type DisplayHdrInfo,
  type FontFamily,
  type History,
  type LayerId,
  type Page,
  type PageId,
  type PageSummary,
  type Preferences,
  type ProjectAnswer,
  type RestoredProject,
  type RunId,
  type Stage,
  type SystemGlass,
} from '@koharu/ipc/protocol'
import { toast } from '@koharu/ui/components/toast'

import i18n from './i18n'
import { useKoharuStore } from './store'

export const projectKey = ['project'] as const
export const pageKey = ['page'] as const
/** Each page Story lists, by its id, whether or not the canvas shows it. */
export const pagesKey = ['pages'] as const
/** Each page's thumbnails, by its id and what they show. */
export const thumbnailKey = ['thumbnail'] as const
/** Each page's reader image for continuous scroll, by id, revision, original, and width bucket. */
export const readerImageKey = ['reader-image'] as const
export const projectsKey = ['projects'] as const
export const deletedProjectsKey = ['deleted-projects'] as const
export const fontsKey = ['fonts'] as const
export const preferencesKey = ['preferences'] as const
export const defaultPreferencesKey = ['default-preferences'] as const
export const modelsKey = ['models'] as const
export const vendorsKey = ['vendors'] as const
export const defaultPromptsKey = ['default-prompts'] as const
export const hardwareKey = ['hardware'] as const
export const hardwareCapabilitiesKey = ['hardware-capabilities'] as const
export const systemGlassKey = ['system-glass'] as const
export const displayHdrKey = ['display-hdr'] as const

/** The open project as the editor lists it: its name, the page the canvas shows, its pages, and
 * its history, read through the scene's own queries. */
export interface ProjectView {
  name: string
  page: PageId | null
  pages: PageSummary[]
  history: History
  /** What the project holds beyond its pages, such as the faces it sets. */
  meta: ProjectAnswer['meta']
  /** Each page's revision when a change last named it, added or changed, which its thumbnail
   * follows whichever page is shown. */
  revisions: Record<PageId, string>
}

declare module '@tanstack/react-query' {
  interface Register {
    /** `activity` is the activity center's row while the mutation runs. */
    mutationMeta: { activity?: ParseKeys }
  }
}

/** An error's toast, whose message copies for a report. */
export function showError(title: string, description: string): void {
  const copy = () =>
    void navigator.clipboard
      .writeText(description)
      .then(() =>
        toast.update(id, { actionProps: { children: i18n.t('common.copied'), onClick: copy } }),
      )
  const id = toast.add({
    type: 'error',
    title,
    description,
    actionProps: { children: i18n.t('common.copy'), onClick: copy },
  })
}

/** A failed command's toast: the desktop rejects with its error's message. */
function report(error: unknown): void {
  showError(
    i18n.t('errors.actionFailed'),
    error instanceof Error
      ? error.message
      : typeof error === 'string'
        ? error
        : i18n.t('errors.unknown'),
  )
}

/** Every command runs as a query or a mutation, whose failure shows here. Commands go to the
 * desktop, not the network, so they run whether or not the browser reports being online. */
export const queryClient = new QueryClient({
  queryCache: new QueryCache({ onError: report }),
  mutationCache: new MutationCache({ onError: report }),
  defaultOptions: {
    queries: {
      networkMode: 'always',
      staleTime: Number.POSITIVE_INFINITY,
      retry: false,
      refetchOnReconnect: false,
      refetchOnWindowFocus: false,
    },
    mutations: { networkMode: 'always' },
  },
})

/** Runs a command whose answer nothing waits on, as a mutation, so a failure shows as any
 * mutation's does. */
export function send<Args extends unknown[]>(
  command: (...args: Args) => Promise<unknown>,
  ...args: Args
): void {
  // TanStack Query never drops a mutation while an observer holds it, and nothing reads a
  // settled command, so let go of it once it settles and let the cache drop it right away.
  const observer = new MutationObserver(queryClient, {
    mutationFn: () => command(...args),
    gcTime: 0,
  })
  void observer
    .mutate()
    .catch(() => undefined)
    .finally(() => observer.reset())
}

/** Retries a pipeline run through the backend scheduler: resumes halted stages
 * in-place while running, or starts a continuation run for strictly the failed
 * and unfinished steps and dismisses the superseded failed job card. */
export function retryPipelineRun(runId: RunId): void {
  send(async () => {
    const nextId = await commands.retryPipeline(runId)
    if (nextId !== runId) {
      useKoharuStore.getState().dismissJob(String(runId))
    }
  })
}

/** Resumes a stopped pipeline run from strictly its unfinished steps, falling
 * back to `runPipeline(..., skip_completed: true)` if the backend's in-memory
 * stop snapshot is no longer present. */
export function resumePipelineRun(
  runId: RunId,
  fallback?: { pages: PageId[]; stages: Stage[] },
): void {
  send(async () => {
    const nextId = await commands.retryPipeline(runId)
    if (nextId !== null) {
      if (nextId !== runId) {
        useKoharuStore.getState().dismissJob(String(runId))
      }
      return
    }
    if (fallback && fallback.pages.length > 0 && fallback.stages.length > 0) {
      await commands.runPipeline({ pages: fallback.pages }, fallback.stages, true)
      useKoharuStore.getState().dismissJob(String(runId))
    }
  })
}

/** Per-page revisions from `events.change` buffered while a background pipeline
 * is running, so coalesced refreshes never drop a changed page's revision. */
let pendingPageRevisions: Record<PageId, string> = {}
let pendingHistory: History | null = null

export function recordPendingPageRevisions(
  pages: readonly PageId[],
  removed: readonly PageId[],
  revision: string,
  history: History,
): void {
  for (const page of removed) {
    delete pendingPageRevisions[page]
  }
  for (const page of pages) {
    pendingPageRevisions[page] = revision
  }
  pendingHistory = history
}

export function clearPendingPageRevisions(): void {
  pendingPageRevisions = {}
  pendingHistory = null
}

/** Applies any buffered background page revisions and history to the cached
 * `projectKey` entry immediately. */
export function flushPendingPageRevisions(): boolean {
  const history = pendingHistory
  const hasRevisions = Object.keys(pendingPageRevisions).length > 0
  if (!hasRevisions && history === null) return false
  const cached = queryClient.getQueryData<ProjectView | null>(projectKey)
  if (!cached) return false
  const revisions = pendingPageRevisions
  pendingPageRevisions = {}
  pendingHistory = null
  queryClient.setQueryData<ProjectView | null>(projectKey, (project) =>
    project
      ? {
          ...project,
          history: history ?? project.history,
          revisions: hasRevisions ? { ...project.revisions, ...revisions } : project.revisions,
        }
      : project,
  )
  return true
}

const projectQuery = queryOptions({
  queryKey: projectKey,
  queryFn: async (): Promise<ProjectView | null> => {
    const name = await commands.getOpenProject()
    if (name === null) {
      clearPendingPageRevisions()
      return null
    }
    const [page, project, history] = await Promise.all([
      commands.getShownPage(),
      commands.query({ query: 'get_project' }),
      commands.query({ query: 'get_history' }),
    ])
    const known = queryClient.getQueryData<ProjectView | null>(projectKey)
    const sameProject = !known || known.name === name
    let revisions = known?.name === name ? known.revisions : {}
    if (sameProject) {
      if (Object.keys(pendingPageRevisions).length > 0) {
        revisions = { ...revisions, ...pendingPageRevisions }
        pendingPageRevisions = {}
      }
      pendingHistory = null
    } else {
      clearPendingPageRevisions()
    }
    return {
      name,
      page,
      pages: (project as ProjectAnswer).pages,
      history: history as History,
      meta: (project as ProjectAnswer).meta,
      revisions,
    }
  },
})

const pageQuery = queryOptions({
  queryKey: pageKey,
  queryFn: async (): Promise<Page | null> => {
    const page = await commands.getShownPage()
    if (page === null) return null
    return (await commands.query({ query: 'get_page', page })) as Page
  },
})

const fontsQuery = queryOptions({
  queryKey: fontsKey,
  queryFn: () => commands.listFonts(),
})

/** The open project, read again after every change the desktop tells. */
export function useProject(enabled = true) {
  return useQuery({ ...projectQuery, enabled })
}

/** The open project's pages, in order. */
export function usePages(enabled = true) {
  return { data: useProject(enabled).data?.pages }
}

/** The page the editor shows, with its layers. */
export function usePage(enabled = true) {
  return useQuery({ ...pageQuery, enabled })
}

/** A page with its layers, and its texts in the scene's reading order, as Story lists them. */
export function usePageStory(page: PageId, enabled = true) {
  return useQuery({
    queryKey: [...pagesKey, page],
    queryFn: async () => {
      const [layers, story] = await Promise.all([
        commands.query({ query: 'get_page', page }),
        commands.query({ query: 'get_story', page }),
      ])
      return { page: layers as Page, story: story as LayerId[] }
    },
    enabled,
  })
}

export function useFonts(enabled = true) {
  return useQuery({ ...fontsQuery, enabled })
}

/** Every GPU the runtime found, best first, once it started on the best, which it does as Koharu
 * launches, or failed to; read again wherever it shows, for the memory free then. */
export function useHardware() {
  return useQuery({
    queryKey: hardwareKey,
    queryFn: () => commands.getHardware(),
    refetchOnMount: 'always',
  })
}

/** Machine CPU core counts, upstream hardware defaults, and active process-startup settings. */
export function useHardwareCapabilities() {
  return useQuery({
    queryKey: hardwareCapabilitiesKey,
    queryFn: () => commands.getHardwareCapabilities(),
    staleTime: Infinity,
  })
}

export const DEFAULT_SYSTEM_GLASS: SystemGlass = {
  native_glass: false,
  interactive_glass: false,
  reduce_transparency: false,
  increase_contrast: false,
  window_corner_radius: 0,
}

export const DEFAULT_DISPLAY_HDR: DisplayHdrInfo = {
  hdr_supported: false,
  dolby_vision_supported: false,
  wide_gamut_supported: false,
  current_edr_headroom: 1.0,
  max_potential_edr_headroom: 1.0,
  enabled: true,
  active: false,
}

/** Live display HDR / Dolby Vision / EDR capabilities and active output state
 * (also updated live via `events.displayHdr`). */
export function useDisplayHdr() {
  return useQuery({
    queryKey: displayHdrKey,
    queryFn: () => commands.getDisplayHdr().catch(() => DEFAULT_DISPLAY_HDR),
    refetchOnMount: 'always',
    refetchOnWindowFocus: true,
    staleTime: 0,
  })
}

/** Current OS Liquid Glass capabilities, public Accessibility display options,
 * and native outer window corner radius (also updated live via `events.systemGlass`). */
export function useSystemGlass() {
  return useQuery({
    queryKey: systemGlassKey,
    queryFn: () => commands.getSystemGlass().catch(() => DEFAULT_SYSTEM_GLASS),
    refetchOnMount: 'always',
    refetchOnWindowFocus: true,
    staleTime: 0,
  })
}

/** The preferences as the desktop last read or saved them, which a failed save shows again: a
 * file that can't be written may not read either. */
let stored: Preferences | undefined

export function usePreferences() {
  return useQuery({
    queryKey: preferencesKey,
    queryFn: async () => (stored = await commands.getPreferences()),
    // The cache keeps the very object a save sent, which the save is known by.
    structuralSharing: false,
  })
}

/** Saves the preferences one save after another. Each save shows at once; what the file holds
 * after it, or held before it if it failed, replaces it only while the cache still holds that
 * save, so an answer never undoes a newer edit, saved or still waiting to be. */
export function useSavePreferences() {
  return useMutation({
    mutationKey: preferencesKey,
    scope: { id: 'preferences' },
    mutationFn: (preferences: Preferences) => commands.savePreferences(preferences),
    onMutate: async (preferences) => {
      await queryClient.cancelQueries({ queryKey: preferencesKey })
      queryClient.setQueryData(preferencesKey, preferences)
    },
    onSettled: (saved, _, preferences) => {
      const providersChanged =
        saved !== undefined && JSON.stringify(stored?.providers) !== JSON.stringify(saved.providers)
      stored = saved ?? stored
      if (queryClient.getQueryData(preferencesKey) === preferences) {
        queryClient.setQueryData(preferencesKey, stored)
      }
      if (providersChanged) void refresh(modelsKey)
    },
  })
}

/** Edits the preferences as a settings page does: each edit shows at once, and saves once the
 * edits pause; `flush` saves one still waiting. */
export function useEditPreferences() {
  const { mutate } = useSavePreferences()
  const save = useDebouncedCallback(mutate, 260, { flushOnExit: true })
  const edit = (preferences: Preferences) => {
    void queryClient.cancelQueries({ queryKey: preferencesKey })
    queryClient.setQueryData(preferencesKey, preferences)
    save(preferences)
  }
  return { edit, flush: save.flush }
}

/** The models the translator and the agent can use. */
export function useModels() {
  return useQuery({ queryKey: modelsKey, queryFn: () => commands.listModels() })
}

/** Forces a live refresh of the models.dev catalog overlay and all configured
 * provider model endpoints, updating the shared `models` query cache. */
export async function refreshLiveModels() {
  const fresh = await commands.refreshModels()
  queryClient.setQueryData(modelsKey, fresh)
  return fresh
}

/** The configured language-model providers and their connection state. */
export function useVendors() {
  return useQuery({ queryKey: vendorsKey, queryFn: () => commands.listVendors() })
}

/** Built-in prompt templates for translation, inpainting, and the agent. */
export function useDefaultPrompts() {
  return useQuery({ queryKey: defaultPromptsKey, queryFn: () => commands.getDefaultPrompts() })
}

/** Factory-default preferences from the desktop backend. */
export function useDefaultPreferences() {
  return useQuery({
    queryKey: defaultPreferencesKey,
    queryFn: () => commands.getDefaultPreferences(),
  })
}

/** The projects the start view lists, read again each time it shows. */
export function useProjects() {
  return useQuery({
    queryKey: projectsKey,
    queryFn: () => commands.listProjects(),
    refetchOnMount: 'always',
  })
}

const deleteToasts = new Map<string, string>()
const deletedReadingModes = new Map<string, boolean>()
const restoringDeleteIds = new Set<string>()

function dismissDeleteToast(id: string): void {
  const toastId = deleteToasts.get(id)
  if (toastId) {
    deleteToasts.delete(id)
    toast.close(toastId)
  }
}

function syncDeleteToasts(remaining: readonly DeletedProject[]): void {
  const live = new Set(remaining.map((item) => item.id))
  for (const [id, toastId] of deleteToasts) {
    if (!live.has(id)) {
      deleteToasts.delete(id)
      deletedReadingModes.delete(id)
      toast.close(toastId)
    }
  }
}

/** Projects deleted during this session that can still be restored, newest first. */
export function useDeletedProjects(enabled = true) {
  return useQuery({
    queryKey: deletedProjectsKey,
    queryFn: async () => {
      const items = await commands.listDeletedProjects()
      syncDeleteToasts(items)
      return items
    },
    refetchOnMount: 'always',
    enabled,
  })
}

/** Moves a managed project into session trash and shows an actionable Undo toast. */
export async function deleteProjectWithUndo(projectName: string): Promise<DeletedProject> {
  const store = useKoharuStore.getState()
  const savedReadingMode =
    projectName in store.projectReadingModes ? store.projectReadingModes[projectName] : undefined
  const deleted = await commands.deleteProject(projectName)
  if (savedReadingMode !== undefined) {
    deletedReadingModes.set(deleted.id, savedReadingMode)
  }
  store.forgetProjectReadingMode(projectName)
  await refresh(projectsKey, deletedProjectsKey)
  const toastId = toast.add({
    type: 'info',
    title: i18n.t('start.deletedToastTitle'),
    description: deleted.name,
    timeout: 10_000,
    actionProps: {
      children: i18n.t('menu.undo'),
      onClick: () => {
        send(undoDeleteProject, deleted.id)
      },
    },
    onClose: () => {
      deleteToasts.delete(deleted.id)
    },
  })
  deleteToasts.set(deleted.id, toastId)
  return deleted
}

/** Restores either the trashed project with `id` or the most recently deleted project. */
export async function undoDeleteProject(id: string | null = null): Promise<RestoredProject | null> {
  const key = id ?? '__latest__'
  if (restoringDeleteIds.has(key)) return null
  restoringDeleteIds.add(key)
  try {
    const restored = await commands.undoDeleteProject(id)
    if (restored) {
      dismissDeleteToast(restored.id)
      const readingMode = deletedReadingModes.get(restored.id)
      if (readingMode !== undefined) {
        deletedReadingModes.delete(restored.id)
        useKoharuStore.getState().restoreProjectReadingMode(restored.name, readingMode)
      }
      await refresh(projectsKey, deletedProjectsKey)
      if (restored.name !== restored.originalName) {
        toast.add({
          type: 'info',
          title: i18n.t('start.restoredRenamedTitle'),
          description: i18n.t('start.restoredRenamedDescription', {
            name: restored.name,
            original: restored.originalName,
          }),
        })
      }
      return restored
    }
    if (id !== null) dismissDeleteToast(id)
    await refresh(deletedProjectsKey)
    return null
  } finally {
    restoringDeleteIds.delete(key)
  }
}

/** Restores multiple chosen deleted projects from delete history, refreshing once at the end. */
export async function restoreDeletedProjects(ids: readonly string[]): Promise<RestoredProject[]> {
  const uniqueIds = [...new Set(ids)].filter((id) => !restoringDeleteIds.has(id))
  if (uniqueIds.length === 0) return []
  for (const id of uniqueIds) restoringDeleteIds.add(id)
  const restoredList: RestoredProject[] = []
  try {
    for (const id of uniqueIds) {
      const restored = await commands.undoDeleteProject(id)
      dismissDeleteToast(id)
      if (!restored) continue
      const readingMode = deletedReadingModes.get(restored.id)
      if (readingMode !== undefined) {
        deletedReadingModes.delete(restored.id)
        useKoharuStore.getState().restoreProjectReadingMode(restored.name, readingMode)
      }
      restoredList.push(restored)
    }
    await refresh(projectsKey, deletedProjectsKey)
    for (const restored of restoredList) {
      if (restored.name !== restored.originalName) {
        toast.add({
          type: 'info',
          title: i18n.t('start.restoredRenamedTitle'),
          description: i18n.t('start.restoredRenamedDescription', {
            name: restored.name,
            original: restored.originalName,
          }),
        })
      }
    }
    return restoredList
  } finally {
    for (const id of uniqueIds) restoringDeleteIds.delete(id)
  }
}

/** Permanently deletes one entry by `id`, or clears all delete history when `id` is `null`. */
export async function purgeDeletedProjects(id: string | null = null): Promise<number> {
  const removed = await commands.purgeDeletedProjects(id)
  if (id === null) {
    for (const [, toastId] of deleteToasts) toast.close(toastId)
    deleteToasts.clear()
    deletedReadingModes.clear()
  } else {
    dismissDeleteToast(id)
    deletedReadingModes.delete(id)
  }
  await refresh(deletedProjectsKey)
  return removed
}

/** Permanently deletes multiple chosen entries from delete history. */
export async function purgeDeletedProjectIds(ids: readonly string[]): Promise<number> {
  const uniqueIds = [...new Set(ids)]
  if (uniqueIds.length === 0) return 0
  let total = 0
  try {
    for (const id of uniqueIds) {
      total += await commands.purgeDeletedProjects(id)
      dismissDeleteToast(id)
      deletedReadingModes.delete(id)
    }
  } finally {
    await refresh(deletedProjectsKey)
  }
  return total
}

export function useFontPreview(font: FontFamily | undefined, enabled = true) {
  return useQuery({
    queryKey: ['font-preview', font?.name],
    queryFn: async () => {
      if (!font) return null
      try {
        return new Uint8Array(await commands.getFontPreview(font.name))
      } catch {
        return null
      }
    },
    enabled: enabled && font !== undefined,
    gcTime: 5 * 60 * 1000,
  })
}

/** A command the activity center lists by `label` while it runs, busy wherever it's used. */
export function useCommand<Args extends unknown[], Result>(
  key: QueryKey,
  command: (...args: Args) => Promise<Result>,
  label: ParseKeys,
) {
  const busy = useIsMutating({ mutationKey: key }) > 0
  const mutation = useMutation({
    mutationKey: key,
    mutationFn: (args: Args) => command(...args),
    meta: { activity: label },
  })
  return { run: (...args: Args) => mutation.mutate(args), busy }
}

/** Imports pages; the project's change arrives as an event. */
export function useImportPages() {
  const { run, busy } = useCommand(['import-pages'], commands.import, 'navigator.importing')
  return { importPages: run, importing: busy }
}

/** Adds the clipboard's image as a page and shows it, as Photoshop shows what it pastes. */
export function usePaste() {
  return useCommand(
    ['import-pages'],
    async () => {
      const page = await commands.import('clipboard')
      if (page === null) return
      const { selectPages, selectLayers } = useKoharuStore.getState()
      selectPages([page])
      selectLayers([])
      await commands.show(page, null)
    },
    'navigator.importing',
  )
}

/** Resolves once the shown page has been read since the call: a read already under way, as a
 * change starts one, is joined rather than started again, and one a later change starts is waited
 * for too. An edit shown before it lands holds until then, so it doesn't flash back. */
export async function readPage(): Promise<void> {
  do await queryClient.refetchQueries({ queryKey: pageKey }, { cancelRefetch: false })
  while (queryClient.isFetching({ queryKey: pageKey }) > 0)
}

export async function refresh(...keys: QueryKey[]): Promise<void> {
  await Promise.all(keys.map((queryKey) => queryClient.invalidateQueries({ queryKey })))
}
