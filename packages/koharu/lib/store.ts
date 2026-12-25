'use client'

import { create } from 'zustand'
import { persist } from 'zustand/middleware'

import type { Keys } from '@/lib/shortcuts'
import type {
  Bounds,
  GlassStyle,
  Grid,
  LayerId,
  Loading,
  PageId,
  PageSummary,
  PipelineEvent,
  ResourceSample,
  RunId,
  Size,
  Stage,
  Stamp,
  SystemResources,
  TokenUsage,
  Tool,
  Transfer,
  Typed,
  Wand,
} from '@koharu/ipc/protocol'

export type CanvasTool = Tool
export const MIN_BRUSH_DIAMETER = 1
export function maxBrushDiameter(size: Size): number {
  // Assume that for all sizes below 2048 width, 128 is sufficient.
  // For anything above, scale by percentage greater than 2048 width.
  return Math.round(Math.max(size.width / 2048, 1.0) * 128)
}

/** The color around the page, as Photoshop's canvas color: the theme's, a gray, or a custom one. */
export type CanvasColor = 'default' | 'black' | 'darkGray' | 'mediumGray' | 'lightGray' | 'custom'

export interface CanvasBrush {
  diameter: number
  color: string
}

/** Where the page shows: a page point `p` sits at `p * zoom + (x, y)` in CSS pixels from the
 * canvas element's corner, turned `turn` degrees clockwise about `(about_x, about_y)`, as the
 * native canvas publishes it. */
export interface Camera {
  zoom: number
  x: number
  y: number
  turn: number
  about_x: number
  about_y: number
  fit_width: boolean
}

/** The right pane's tabs. */
export type Panel = 'layers' | 'story' | 'agent'
export type SettingsTab =
  | 'appearance'
  | 'canvas'
  | 'keyboard'
  | 'hardware'
  | 'pipeline'
  | 'providers'
  | 'translation'
  | 'typesetting'
  | 'gallery'
export type PipelineScope = 'selected-pages' | 'untranslated-pages' | 'project'
export type ExportImageChoice = 'png' | 'jpeg' | 'webp' | 'avif' | 'jxl'
export type ReaderLayout = 'continuous' | 'single' | 'spread'
export type ReaderFit = 'width' | 'window'
export const pipelineStages: readonly Stage[] = ['detect', 'recognize', 'inpaint', 'translate']

export const DEFAULT_LIQUID_GLASS: GlassStyle = 'regular'
export const DEFAULT_HDR_ENABLED = false

export const DEFAULT_CANVAS_SETTINGS = {
  rulers: false,
  grid: { shown: false, snap: true, every: 100, subdivisions: 4 } as Grid,
  canvasColor: 'default' as CanvasColor,
  customCanvasColor: '#808080',
  editFitWidth: false,
  editScrollPages: false,
  readerLayout: 'continuous' as ReaderLayout,
  readerFit: 'width' as ReaderFit,
  readerBorderless: false,
} as const

/** Pages still needing work for `stages`: includes undetected (`texts === 0`)
 * pages when `detect` is part of the run, otherwise pages with untranslated blocks. */
export function untranslatedPageIds(
  pages: readonly PageSummary[],
  stages: readonly Stage[],
): PageId[] {
  const includeUndetected = stages.includes('detect')
  return pages
    .filter((page) =>
      includeUndetected
        ? page.texts === 0 || page.translated < page.texts
        : page.texts > 0 && page.translated < page.texts,
    )
    .map((page) => page.id)
}

const downstreamStages: Record<Stage, readonly Stage[]> = {
  detect: ['recognize', 'inpaint', 'translate'],
  recognize: ['translate'],
  inpaint: [],
  translate: [],
}

export interface RetryPlan {
  jobIds: string[]
  runIds: RunId[]
  pages: PageId[]
  stages: Stage[]
}

export function jobHasHaltedStage(job: Job): boolean {
  return Object.values(job.stageStats).some((stat) => Boolean(stat?.halted))
}

/** Whether `page` has no translations yet while an active pipeline run is still
 * scheduled to translate it, so Read mode keeps showing the original scan
 * instead of blank inpainted bubbles until translation lands. */
export function isPageAwaitingTranslation(
  page: Pick<PageSummary, 'id' | 'translated'>,
  jobs: Readonly<Record<string, Job>>,
): boolean {
  if (page.translated > 0) return false
  for (const job of Object.values(jobs)) {
    if (job.state !== 'running') continue
    if (job.stageStats.translate?.halted) continue
    const planned = job.pageStages[page.id]
    const hasTranslate =
      planned && planned.length > 0
        ? planned.includes('translate')
        : job.stages.includes('translate') && job.pages.includes(page.id)
    if (!hasTranslate) continue
    const step = job.pageStats[page.id]?.stages.translate
    if (!step || step.state === 'running') return true
  }
  return false
}

/** Summarizes retryable jobs, pages, and stages across failed runs and live
 * runs with a halted stage: uses each page's planned stages so pre-skipped
 * stages are never miscounted as incomplete. */
export function retryPlanForJobs(
  jobs: readonly Job[],
  validPageIds: ReadonlySet<PageId>,
): RetryPlan {
  const retryableJobs = jobs.filter(
    (job) =>
      (job.state === 'failed' || (job.state === 'running' && jobHasHaltedStage(job))) &&
      (job.failed.some((id) => validPageIds.has(id)) ||
        job.pages.some((id) => validPageIds.has(id))),
  )
  if (retryableJobs.length === 0) {
    return { jobIds: [], runIds: [], pages: [], stages: [] }
  }

  const pageSet = new Set<PageId>()
  const stageSet = new Set<Stage>()
  const includedJobs: Job[] = []

  for (const job of retryableJobs) {
    const runStages =
      job.stages.length > 0
        ? pipelineStages.filter((stage) => job.stages.includes(stage))
        : job.failedStages.length > 0
          ? job.failedStages
          : [...pipelineStages]
    const candidatePages = [...new Set([...job.pages, ...job.failed])].filter((id) =>
      validPageIds.has(id),
    )
    const isRunningHalted = job.state === 'running'
    const haltedStages = isRunningHalted
      ? pipelineStages.filter((stage) => Boolean(job.stageStats[stage]?.halted))
      : []
    let contributed = false

    for (const pageId of candidatePages) {
      const pageStat = job.pageStats[pageId]
      const plannedForPage =
        job.pageStages[pageId] && job.pageStages[pageId].length > 0
          ? pipelineStages.filter((stage) => job.pageStages[pageId].includes(stage))
          : runStages
      const scopeStages = isRunningHalted
        ? plannedForPage.filter((stage) => haltedStages.includes(stage))
        : plannedForPage
      if (scopeStages.length === 0) continue

      const pageFailedStages = scopeStages.filter(
        (stage) =>
          pageStat?.stages[stage]?.state === 'failed' ||
          (pageStat?.stages[stage] === undefined &&
            job.failed.includes(pageId) &&
            job.failedStages.includes(stage)),
      )
      const pageIncompleteStages = scopeStages.filter((stage) => {
        const step = pageStat?.stages[stage]
        return !step || (step.state !== 'done' && step.state !== 'skipped')
      })

      if (pageFailedStages.length === 0 && pageIncompleteStages.length === 0) {
        continue
      }

      contributed = true
      pageSet.add(pageId)
      for (const stage of pageIncompleteStages) {
        stageSet.add(stage)
      }
      for (const failedStage of pageFailedStages) {
        stageSet.add(failedStage)
        if (!isRunningHalted) {
          for (const next of downstreamStages[failedStage]) {
            if (plannedForPage.includes(next)) {
              stageSet.add(next)
            }
          }
        }
      }
    }

    if (contributed) {
      includedJobs.push(job)
    }
  }

  const pages = [...validPageIds].filter((id) => pageSet.has(id))
  const stages = pipelineStages.filter((stage) => stageSet.has(stage))

  return {
    jobIds: includedJobs.map((job) => String(job.id)),
    runIds: includedJobs.map((job) => job.id),
    pages,
    stages,
  }
}

/** Summarizes stopped runs that still have unfinished steps so the UI can
 * offer a direct Resume action continuing strictly from what did not finish. */
export function resumePlanForJobs(
  jobs: readonly Job[],
  validPageIds: ReadonlySet<PageId>,
): RetryPlan {
  const stoppedJobs = jobs.filter(
    (job) =>
      job.state === 'stopped' &&
      (job.pages.some((id) => validPageIds.has(id)) ||
        (job.pages.length === 0 && job.total > 0 && job.completed < effectiveJobTotal(job))),
  )
  if (stoppedJobs.length === 0) {
    return { jobIds: [], runIds: [], pages: [], stages: [] }
  }

  const pageSet = new Set<PageId>()
  const stageSet = new Set<Stage>()
  const includedJobs: Job[] = []

  for (const job of stoppedJobs) {
    const runStages =
      job.stages.length > 0
        ? pipelineStages.filter((stage) => job.stages.includes(stage))
        : [...pipelineStages]
    const candidatePages = job.pages.filter((id) => validPageIds.has(id))
    let contributed = false

    for (const pageId of candidatePages) {
      const pageStat = job.pageStats[pageId]
      const plannedForPage =
        job.pageStages[pageId] && job.pageStages[pageId].length > 0
          ? pipelineStages.filter((stage) => job.pageStages[pageId].includes(stage))
          : runStages
      if (plannedForPage.length === 0) continue

      const pageIncompleteStages = plannedForPage.filter((stage) => {
        const step = pageStat?.stages[stage]
        return !step || (step.state !== 'done' && step.state !== 'skipped')
      })
      if (pageIncompleteStages.length === 0) continue

      contributed = true
      pageSet.add(pageId)
      for (const stage of pageIncompleteStages) {
        stageSet.add(stage)
      }
    }

    if (
      !contributed &&
      candidatePages.length === 0 &&
      job.total > 0 &&
      job.completed < effectiveJobTotal(job)
    ) {
      contributed = true
      for (const stage of runStages) stageSet.add(stage)
    }

    if (contributed) {
      includedJobs.push(job)
    }
  }

  const pages = [...validPageIds].filter((id) => pageSet.has(id))
  const stages = pipelineStages.filter((stage) => stageSet.has(stage))

  return {
    jobIds: includedJobs.map((job) => String(job.id)),
    runIds: includedJobs.map((job) => job.id),
    pages,
    stages,
  }
}

export interface StepTelemetry {
  state: 'running' | 'done' | 'skipped' | 'failed'
  startedAt: number
  endedAt: number | null
  elapsedMs: number
  queueWaitMs: number
  inferenceMs: number
  batchId: number | null
  tokens: TokenUsage | null
  resources: ResourceSample | null
  error: string | null
}

export interface BatchTelemetry {
  batchId: number
  stage: Stage
  pages: PageId[]
  model: string
  state: 'running' | 'done' | 'split' | 'failed' | 'stopped'
  startedAt: number
  endedAt: number | null
  elapsedMs: number
  queueWaitMs: number
  tokens: TokenUsage | null
  resources: ResourceSample | null
}

export interface StageRetryStatus {
  attempt: number
  status: number | null
  retryAt: number
  waitMs: number
  reason: string
}

export interface StageTelemetry {
  total: number
  completed: number
  skipped: number
  failed: number
  active: number
  halted: boolean
  error: string | null
  retrying: StageRetryStatus | null
  elapsedMs: number
  queueWaitMs: number
  inferenceMs: number
  ewmaMs: number | null
  peakRamBytes: number | null
  peakVramBytes: number | null
  avgCpuPercent: number | null
  cpuSum: number
  cpuSamples: number
  tokens: TokenUsage
}

export interface PageTelemetry {
  page: PageId
  elapsedMs: number
  peakRamBytes: number | null
  peakVramBytes: number | null
  tokens: TokenUsage
  stages: Partial<Record<Stage, StepTelemetry>>
}

/** A pipeline run as the activity center shows it, from the pipeline's events. */
export interface Job {
  id: RunId
  state: 'running' | 'done' | 'failed' | 'stopped'
  /** The page stages done, of `total`. */
  completed: number
  total: number
  /** Remaining steps dropped when an isolated stage stopped early. */
  haltedSteps: number
  /** The stage started last, and its page. */
  stage: Stage | null
  page: PageId | null
  error: string | null
  /** Unique pages a stage failed on, in failure order. */
  failed: PageId[]
  /** Stages that failed on at least one page, in pipeline order. */
  failedStages: Stage[]
  startedAt: number
  endedAt: number | null
  elapsedMs: number | null
  pages: PageId[]
  stages: Stage[]
  /** Exact stages planned per page in this run. */
  pageStages: Record<string, Stage[]>
  /** Currently executing page-stage pairs, keyed by `${page}:${stage}`. */
  active: Record<string, { page: PageId; stage: Stage; batchId: number | null; startedAt: number }>
  stageStats: Partial<Record<Stage, StageTelemetry>>
  batches: BatchTelemetry[]
  pageStats: Record<string, PageTelemetry>
  peakRamBytes: number | null
  peakVramBytes: number | null
  avgCpuPercent: number | null
  tokens: TokenUsage
}

interface KoharuStore {
  initialized: boolean
  jobs: Record<string, Job>
  downloads: Record<string, Transfer>
  resources: SystemResources | null
  /** None while the canvas element is new, until the native canvas places the page in it. */
  camera: Camera | null
  /** Where the canvas's selection lies on the page as it's laid out, a point text's lines
   * included. */
  selectionBounds: Bounds | null
  /** The scale the canvas fits the selection's text at, 1 at its set size; none while the
   * selection shares none. */
  fitScale: number | null
  /** Where the area the canvas's marquee, lasso, and magic wand marked lies on the page. */
  area: Bounds | null
  /** The text the canvas is typing into, and its selected characters' style. */
  typing: Typed | null
  /** The colour the canvas's picker picked last, numbered so a repeat counts. */
  picked: { color: string; serial: number } | null
  selectedLayers: LayerId[]
  /** The selection the canvas has, so one it published isn't sent back to it. */
  canvasSelection: LayerId[]
  selectedPages: PageId[]
  tool: CanvasTool
  brush: CanvasBrush
  wand: Wand
  stamp: Stamp
  /** The right pane's tab, which the canvas numbers the texts for while it's Story. */
  panel: Panel
  /** The text whose Story entry the pointer is over, outlined on the canvas. */
  storyHover: LayerId | null
  processingScope: PipelineScope
  processingStages: Stage[]
  settingsOpen: boolean
  /** The tab Settings opens on. */
  settingsTab: SettingsTab
  /** Whether the canvas shows the page's scan alone. */
  original: boolean
  /** Whether the canvas shows its rulers, as Photoshop's View → Rulers. */
  rulers: boolean
  /** The grid over the page, and whether a drag snaps to it. */
  grid: Grid
  canvasColor: CanvasColor
  /** The custom color, kept while another is picked, as Photoshop keeps its last one. */
  customCanvasColor: string
  /** The keys the user gave commands and tools, as Settings → Keyboard sets them. */
  shortcuts: Keys
  /** Whether the History window shows over the canvas. */
  historyOpen: boolean
  /** Whether the start view shows the gallery, not the projects. */
  galleryOpen: boolean
  /** Whether the main window reads the open project, not edits it. */
  reading: boolean
  /** Liquid Glass material style matching AppKit `NSGlassEffectViewStyle`. */
  liquidGlass: GlassStyle
  /** Whether HDR / Dolby Vision (EDR) display compositing is enabled when supported. */
  hdrEnabled: boolean
  /** Last remembered Read/Edit mode per project name. */
  projectReadingModes: Record<string, boolean>
  /** How pages are laid out in Read mode (continuous vertical scroll by default). */
  readerLayout: ReaderLayout
  /** How pages fit the viewport in Read mode (fit width by default). */
  readerFit: ReaderFit
  /** Whether Read mode hides the top title bar and window chrome edge-to-edge until hovered. */
  readerBorderless: boolean
  /** Whether Edit mode opens and switches pages fitted to canvas width by default. */
  editFitWidth: boolean
  /** Whether scrolling past a page's top or bottom edge advances pages in Edit mode. */
  editScrollPages: boolean
  /** Last image format chosen in the CBZ export dialog. */
  exportCbzFormat: ExportImageChoice
  /** Last JPEG/WebP quality chosen in the export dialog. */
  exportQuality: number
  /** How far an extension's chapter loading into the open project went. */
  loading: Loading | null
  selectPages: (pages: PageId[]) => void
  showPanel: (panel: Panel) => void
  setStoryHover: (layer: LayerId | null) => void
  setProcessingScope: (scope: PipelineScope) => void
  setProcessingStages: (stages: Stage[]) => void
  setSettingsOpen: (open: boolean, tab?: SettingsTab) => void
  setSettingsTab: (tab: SettingsTab) => void
  setOriginal: (original: boolean) => void
  setRulers: (rulers: boolean) => void
  setGrid: (grid: Partial<Grid>) => void
  setCanvasColor: (color: CanvasColor) => void
  setCustomCanvasColor: (color: string) => void
  setShortcuts: (shortcuts: Keys) => void
  setHistoryOpen: (open: boolean) => void
  setGalleryOpen: (open: boolean) => void
  setReading: (reading: boolean) => void
  setLiquidGlass: (style: GlassStyle) => void
  setHdrEnabled: (enabled: boolean) => void
  setProjectReadingMode: (projectName: string, reading: boolean) => void
  restoreProjectReadingMode: (projectName: string, reading: boolean) => void
  forgetProjectReadingMode: (projectName: string) => void
  renameProjectReadingMode: (from: string, to: string) => void
  setReaderLayout: (layout: ReaderLayout) => void
  setReaderFit: (fit: ReaderFit) => void
  setReaderBorderless: (borderless: boolean) => void
  setEditFitWidth: (fitWidth: boolean) => void
  setEditScrollPages: (scrollPages: boolean) => void
  setExportCbzFormat: (format: ExportImageChoice) => void
  setExportQuality: (quality: number) => void
  selectLayers: (layers: LayerId[]) => void
  setTool: (tool: CanvasTool) => void
  setBrush: (brush: CanvasBrush) => void
  setWand: (wand: Partial<Wand>) => void
  setStamp: (stamp: Partial<Stamp>) => void
  resetCanvasSettings: () => void
  resetAllWorkspaceSettings: () => void
  dismissJob: (id: string) => void
  dismissDownload: (id: number) => void
}

export const useKoharuStore = create<KoharuStore>()(
  persist(
    (set) => ({
      initialized: false,
      jobs: {},
      downloads: {},
      resources: null,
      camera: null,
      selectionBounds: null,
      fitScale: null,
      area: null,
      typing: null,
      picked: null,
      selectedLayers: [],
      canvasSelection: [],
      selectedPages: [],
      tool: 'select',
      brush: { diameter: 48, color: '#FFFFFF' },
      // Photoshop's defaults, as the canvas's.
      wand: { tolerance: 32, contiguous: true, antialias: true },
      stamp: { aligned: true },
      panel: 'layers',
      storyHover: null,
      processingScope: 'project',
      processingStages: [...pipelineStages],
      settingsOpen: false,
      settingsTab: 'appearance',
      original: false,
      rulers: DEFAULT_CANVAS_SETTINGS.rulers,
      grid: { ...DEFAULT_CANVAS_SETTINGS.grid },
      canvasColor: DEFAULT_CANVAS_SETTINGS.canvasColor,
      customCanvasColor: DEFAULT_CANVAS_SETTINGS.customCanvasColor,
      shortcuts: {},
      historyOpen: false,
      galleryOpen: false,
      reading: false,
      liquidGlass: DEFAULT_LIQUID_GLASS,
      hdrEnabled: DEFAULT_HDR_ENABLED,
      projectReadingModes: {},
      readerLayout: DEFAULT_CANVAS_SETTINGS.readerLayout,
      readerFit: DEFAULT_CANVAS_SETTINGS.readerFit,
      readerBorderless: DEFAULT_CANVAS_SETTINGS.readerBorderless,
      editFitWidth: DEFAULT_CANVAS_SETTINGS.editFitWidth,
      editScrollPages: DEFAULT_CANVAS_SETTINGS.editScrollPages,
      exportCbzFormat: 'png',
      exportQuality: 90,
      loading: null,
      selectPages: (selectedPages) => set({ selectedPages: [...new Set(selectedPages)] }),
      showPanel: (panel) => set({ panel, storyHover: null }),
      setStoryHover: (storyHover) => set({ storyHover }),
      setProcessingScope: (processingScope) => set({ processingScope }),
      setProcessingStages: (processingStages) => set({ processingStages }),
      setSettingsOpen: (settingsOpen, tab) =>
        set((state) => ({
          settingsOpen,
          settingsTab: tab ?? (settingsOpen ? state.settingsTab : 'appearance'),
        })),
      setSettingsTab: (settingsTab) => set({ settingsTab }),
      setOriginal: (original) => set({ original }),
      setRulers: (rulers) => set({ rulers }),
      setGrid: (grid) => set((state) => ({ grid: { ...state.grid, ...grid } })),
      setCanvasColor: (canvasColor) => set({ canvasColor }),
      setCustomCanvasColor: (customCanvasColor) => set({ customCanvasColor }),
      setShortcuts: (shortcuts) => set({ shortcuts }),
      setHistoryOpen: (historyOpen) => set({ historyOpen }),
      setGalleryOpen: (galleryOpen) => set({ galleryOpen }),
      setReading: (reading) => set({ reading }),
      setLiquidGlass: (liquidGlass) => set({ liquidGlass }),
      setHdrEnabled: (hdrEnabled) => set({ hdrEnabled }),
      setProjectReadingMode: (projectName, reading) =>
        set((state) => ({
          reading,
          projectReadingModes: { ...state.projectReadingModes, [projectName]: reading },
        })),
      restoreProjectReadingMode: (projectName, reading) =>
        set((state) => ({
          projectReadingModes: { ...state.projectReadingModes, [projectName]: reading },
        })),
      forgetProjectReadingMode: (projectName) =>
        set((state) => {
          if (!(projectName in state.projectReadingModes)) return state
          const next = { ...state.projectReadingModes }
          delete next[projectName]
          return { projectReadingModes: next }
        }),
      renameProjectReadingMode: (from, to) =>
        set((state) => {
          if (!(from in state.projectReadingModes)) return state
          const next = { ...state.projectReadingModes }
          next[to] = next[from]
          delete next[from]
          return { projectReadingModes: next }
        }),
      setReaderLayout: (readerLayout) => set({ readerLayout }),
      setReaderFit: (readerFit) => set({ readerFit }),
      setReaderBorderless: (readerBorderless) => set({ readerBorderless }),
      setEditFitWidth: (editFitWidth) => set({ editFitWidth }),
      setEditScrollPages: (editScrollPages) => set({ editScrollPages }),
      setExportCbzFormat: (exportCbzFormat) => set({ exportCbzFormat }),
      setExportQuality: (exportQuality) => set({ exportQuality }),
      selectLayers: (selectedLayers) => set({ selectedLayers: [...new Set(selectedLayers)] }),
      setTool: (tool) => set({ tool }),
      setBrush: (brush) => set({ brush }),
      setWand: (wand) => set((state) => ({ wand: { ...state.wand, ...wand } })),
      setStamp: (stamp) => set((state) => ({ stamp: { ...state.stamp, ...stamp } })),
      resetCanvasSettings: () =>
        set((state) => ({
          grid: {
            ...state.grid,
            every: DEFAULT_CANVAS_SETTINGS.grid.every,
            subdivisions: DEFAULT_CANVAS_SETTINGS.grid.subdivisions,
          },
          canvasColor: DEFAULT_CANVAS_SETTINGS.canvasColor,
          customCanvasColor: DEFAULT_CANVAS_SETTINGS.customCanvasColor,
          editFitWidth: DEFAULT_CANVAS_SETTINGS.editFitWidth,
          editScrollPages: DEFAULT_CANVAS_SETTINGS.editScrollPages,
          readerLayout: DEFAULT_CANVAS_SETTINGS.readerLayout,
          readerFit: DEFAULT_CANVAS_SETTINGS.readerFit,
          readerBorderless: DEFAULT_CANVAS_SETTINGS.readerBorderless,
        })),
      resetAllWorkspaceSettings: () =>
        set({
          tool: 'select',
          brush: { diameter: 48, color: '#FFFFFF' },
          wand: { tolerance: 32, contiguous: true, antialias: true },
          stamp: { aligned: true },
          rulers: DEFAULT_CANVAS_SETTINGS.rulers,
          grid: { ...DEFAULT_CANVAS_SETTINGS.grid },
          canvasColor: DEFAULT_CANVAS_SETTINGS.canvasColor,
          customCanvasColor: DEFAULT_CANVAS_SETTINGS.customCanvasColor,
          liquidGlass: DEFAULT_LIQUID_GLASS,
          hdrEnabled: DEFAULT_HDR_ENABLED,
          shortcuts: {},
          processingScope: 'project',
          processingStages: [...pipelineStages],
          readerLayout: DEFAULT_CANVAS_SETTINGS.readerLayout,
          readerFit: DEFAULT_CANVAS_SETTINGS.readerFit,
          readerBorderless: DEFAULT_CANVAS_SETTINGS.readerBorderless,
          editFitWidth: DEFAULT_CANVAS_SETTINGS.editFitWidth,
          editScrollPages: DEFAULT_CANVAS_SETTINGS.editScrollPages,
          exportCbzFormat: 'png',
          exportQuality: 90,
        }),
      dismissJob: (id) =>
        set((state) => {
          const jobs = { ...state.jobs }
          delete jobs[id]
          return { jobs }
        }),
      dismissDownload: (id) =>
        set((state) => {
          const downloads = { ...state.downloads }
          delete downloads[String(id)]
          return { downloads }
        }),
    }),
    {
      name: 'koharu.workspace',
      // The choices a user makes once and expects again next time, as Photoshop keeps its tool,
      // brush, tool options, rulers, grid, canvas color, and keys; what's selected, running, or
      // open starts afresh.
      partialize: ({
        tool,
        brush,
        wand,
        stamp,
        rulers,
        grid,
        canvasColor,
        customCanvasColor,
        liquidGlass,
        hdrEnabled,
        shortcuts,
        processingScope,
        processingStages,
        galleryOpen,
        readerLayout,
        readerFit,
        readerBorderless,
        editFitWidth,
        editScrollPages,
        exportCbzFormat,
        exportQuality,
        projectReadingModes,
      }) => ({
        tool,
        brush,
        wand,
        stamp,
        rulers,
        grid,
        canvasColor,
        customCanvasColor,
        liquidGlass,
        hdrEnabled,
        shortcuts,
        processingScope,
        processingStages,
        galleryOpen,
        readerLayout,
        readerFit,
        readerBorderless,
        editFitWidth,
        editScrollPages,
        exportCbzFormat,
        exportQuality,
        projectReadingModes,
      }),
      merge: (persisted, current) => {
        const next = { ...current, ...(persisted as Partial<KoharuStore>) }
        if (
          next.liquidGlass !== 'off' &&
          next.liquidGlass !== 'regular' &&
          next.liquidGlass !== 'clear'
        ) {
          next.liquidGlass = DEFAULT_LIQUID_GLASS
        }
        return next
      },
    },
  ),
)

/** Every run's events so far, as the editor loads. */
export function receiveRuns(events: PipelineEvent[]): void {
  const jobs: Record<string, Job> = {}
  for (const event of events) jobs[String(event.run)] = fold(jobs[String(event.run)], event)
  useKoharuStore.setState({ initialized: true, jobs })
}

export function receivePipeline(event: PipelineEvent): void {
  useKoharuStore.setState((state) => ({
    jobs: { ...state.jobs, [String(event.run)]: fold(state.jobs[String(event.run)], event) },
  }))
}

/** Folds a coalesced burst of pipeline events in a single Zustand store commit,
 * preventing rapid per-page stage events from triggering redundant React renders
 * and CEF repaints during large multi-page runs. */
export function receivePipelineBatch(events: readonly PipelineEvent[]): void {
  if (events.length === 0) return
  useKoharuStore.setState((state) => {
    const jobs = { ...state.jobs }
    for (const event of events) {
      const key = String(event.run)
      jobs[key] = fold(jobs[key], event)
    }
    return { jobs }
  })
}

/** `job` with a page a stage failed on, which shows once the run ends. */
function failed(
  job: Job,
  { page, stage, reason }: { page: PageId; stage: Stage; reason: string },
): Job {
  const pages = job.failed.includes(page) ? job.failed : [...job.failed, page]
  const stages = job.failedStages.includes(stage)
    ? job.failedStages
    : pipelineStages.filter(
        (candidate) => candidate === stage || job.failedStages.includes(candidate),
      )
  return { ...job, error: reason, failed: pages, failedStages: stages }
}

function emptyTokens(): TokenUsage {
  return { input: 0, output: 0, cached: 0 }
}

function addTokens(a: TokenUsage, b: TokenUsage | null | undefined): TokenUsage {
  if (!b) return a
  return {
    input: a.input + (b.input ?? 0),
    output: a.output + (b.output ?? 0),
    cached: a.cached + (b.cached ?? 0),
  }
}

function maxOpt(a: number | null, b: number | null | undefined): number | null {
  if (b == null) return a
  return a == null ? b : Math.max(a, b)
}

function emptyStageTelemetry(total: number): StageTelemetry {
  return {
    total,
    completed: 0,
    skipped: 0,
    failed: 0,
    active: 0,
    halted: false,
    error: null,
    retrying: null,
    elapsedMs: 0,
    queueWaitMs: 0,
    inferenceMs: 0,
    ewmaMs: null,
    peakRamBytes: null,
    peakVramBytes: null,
    avgCpuPercent: null,
    cpuSum: 0,
    cpuSamples: 0,
    tokens: emptyTokens(),
  }
}

function emptyPageTelemetry(page: PageId): PageTelemetry {
  return {
    page,
    elapsedMs: 0,
    peakRamBytes: null,
    peakVramBytes: null,
    tokens: emptyTokens(),
    stages: {},
  }
}

function fold(job: Job | undefined, event: PipelineEvent): Job {
  const now = Date.now()
  const current: Job = job ?? {
    id: event.run,
    state: 'running',
    completed: 0,
    total: 0,
    haltedSteps: 0,
    stage: null,
    page: null,
    error: null,
    failed: [],
    failedStages: [],
    startedAt: now,
    endedAt: null,
    elapsedMs: null,
    pages: [],
    stages: [],
    pageStages: {},
    active: {},
    stageStats: {},
    batches: [],
    pageStats: {},
    peakRamBytes: null,
    peakVramBytes: null,
    avgCpuPercent: null,
    tokens: emptyTokens(),
  }
  switch (event.kind) {
    case 'queued': {
      const pages = event.pages ?? []
      const stages = event.stages ?? []
      const stageSteps = event.stage_steps ?? {}
      const pageStages: Record<string, Stage[]> = {}
      if (event.page_stages) {
        for (const [pageId, planned] of Object.entries(event.page_stages)) {
          if (planned) pageStages[pageId] = planned
        }
      }
      const stageStats: Partial<Record<Stage, StageTelemetry>> = {}
      for (const stage of stages) {
        const stageTotal = stageSteps[stage] ?? pages.length
        stageStats[stage] = emptyStageTelemetry(stageTotal)
      }
      const pageStats: Record<string, PageTelemetry> = {}
      for (const page of pages) {
        pageStats[page] = emptyPageTelemetry(page)
      }
      return {
        ...current,
        total: event.steps,
        pages,
        stages,
        pageStages,
        startedAt: event.started_at_ms || now,
        stageStats,
        pageStats,
      }
    }
    case 'batch_started': {
      const startedAt = event.started_at_ms || now
      const batch: BatchTelemetry = {
        batchId: event.batch_id,
        stage: event.stage,
        pages: event.pages,
        model: event.model,
        state: 'running',
        startedAt,
        endedAt: null,
        elapsedMs: 0,
        queueWaitMs: 0,
        tokens: null,
        resources: null,
      }
      // Keep active entries linked to the latest batch (e.g. after a split retry
      // or a local model load that started page 0 before batch creation).
      let active = current.active
      let activeChanged = false
      for (const page of event.pages) {
        const key = `${page}:${event.stage}`
        if (key in active) {
          if (!activeChanged) {
            active = { ...active }
            activeChanged = true
          }
          active[key] = { ...active[key], batchId: event.batch_id, startedAt }
        }
      }
      const prevStage = current.stageStats[event.stage]
      const stageStats =
        prevStage?.retrying != null
          ? { ...current.stageStats, [event.stage]: { ...prevStage, retrying: null } }
          : current.stageStats
      return {
        ...current,
        active,
        stageStats,
        batches: [...current.batches.filter((b) => b.batchId !== event.batch_id), batch],
      }
    }
    case 'batch_finished': {
      const idx = current.batches.findIndex((b) => b.batchId === event.batch_id)
      const existing = idx >= 0 ? current.batches[idx] : null
      const updated: BatchTelemetry = {
        batchId: event.batch_id,
        stage: event.stage,
        pages: event.pages,
        model: existing?.model ?? '',
        state: event.split ? 'split' : 'done',
        startedAt: existing?.startedAt ?? Math.max(0, now - event.elapsed_ms),
        endedAt: now,
        elapsedMs: event.elapsed_ms,
        queueWaitMs: event.queue_wait_ms,
        tokens: event.tokens,
        resources: event.resources,
      }
      const batches =
        idx >= 0
          ? [...current.batches.slice(0, idx), updated, ...current.batches.slice(idx + 1)]
          : [...current.batches, updated]
      const prevStage = current.stageStats[event.stage] ?? emptyStageTelemetry(current.pages.length)
      const nextStage: StageTelemetry = {
        ...prevStage,
        retrying: null,
        tokens: addTokens(prevStage.tokens, event.tokens),
        peakRamBytes: maxOpt(prevStage.peakRamBytes, event.resources?.ram_bytes),
        peakVramBytes: maxOpt(prevStage.peakVramBytes, event.resources?.vram_bytes),
      }
      return {
        ...current,
        batches,
        stageStats: { ...current.stageStats, [event.stage]: nextStage },
        peakRamBytes: maxOpt(current.peakRamBytes, event.resources?.ram_bytes),
        peakVramBytes: maxOpt(current.peakVramBytes, event.resources?.vram_bytes),
        tokens: addTokens(current.tokens, event.tokens),
      }
    }
    case 'started': {
      const key = `${event.page}:${event.stage}`
      const startedAt = event.started_at_ms || now
      const active = {
        ...current.active,
        [key]: {
          page: event.page,
          stage: event.stage,
          batchId: event.batch_id ?? null,
          startedAt,
        },
      }
      const prevStage = current.stageStats[event.stage] ?? emptyStageTelemetry(current.pages.length)
      const alreadyActive = key in current.active
      const nextStage: StageTelemetry = {
        ...prevStage,
        active: alreadyActive ? prevStage.active : prevStage.active + 1,
      }
      const prevPage = current.pageStats[event.page] ?? emptyPageTelemetry(event.page)
      const nextPage: PageTelemetry = {
        ...prevPage,
        stages: {
          ...prevPage.stages,
          [event.stage]: {
            state: 'running',
            startedAt,
            endedAt: null,
            elapsedMs: 0,
            queueWaitMs: 0,
            inferenceMs: 0,
            batchId: event.batch_id ?? null,
            tokens: null,
            resources: null,
            error: null,
          },
        },
      }
      return {
        ...current,
        stage: event.stage,
        page: event.page,
        active,
        stageStats: { ...current.stageStats, [event.stage]: nextStage },
        pageStats: { ...current.pageStats, [event.page]: nextPage },
      }
    }
    case 'finished': {
      const key = `${event.page}:${event.stage}`
      const activeEntry = current.active[key]
      const active = { ...current.active }
      delete active[key]
      const skipped = Boolean(event.skipped)
      const elapsedMs = event.elapsed_ms ?? 0
      const queueWaitMs = event.queue_wait_ms ?? 0
      const inferenceMs = event.inference_ms ?? 0
      const resources = event.resources ?? null
      const tokens = event.tokens ?? null
      const prevStage = current.stageStats[event.stage] ?? emptyStageTelemetry(current.pages.length)
      // Smooth EWMA for stable ETA estimates; ignore skipped/0ms pages when another estimate exists.
      const ewmaMs =
        !skipped && elapsedMs > 0
          ? prevStage.ewmaMs == null
            ? elapsedMs
            : prevStage.ewmaMs * 0.7 + elapsedMs * 0.3
          : prevStage.ewmaMs
      const cpuSum =
        resources?.cpu_percent != null ? prevStage.cpuSum + resources.cpu_percent : prevStage.cpuSum
      const cpuSamples =
        resources?.cpu_percent != null ? prevStage.cpuSamples + 1 : prevStage.cpuSamples
      const nextStage: StageTelemetry = {
        ...prevStage,
        completed: prevStage.completed + (skipped ? 0 : 1),
        skipped: prevStage.skipped + (skipped ? 1 : 0),
        active: Math.max(0, prevStage.active - (activeEntry ? 1 : 0)),
        retrying: null,
        elapsedMs: prevStage.elapsedMs + elapsedMs,
        queueWaitMs: prevStage.queueWaitMs + queueWaitMs,
        inferenceMs: prevStage.inferenceMs + inferenceMs,
        ewmaMs,
        peakRamBytes: maxOpt(prevStage.peakRamBytes, resources?.ram_bytes),
        peakVramBytes: maxOpt(prevStage.peakVramBytes, resources?.vram_bytes),
        cpuSum,
        cpuSamples,
        avgCpuPercent: cpuSamples > 0 ? cpuSum / cpuSamples : prevStage.avgCpuPercent,
        tokens: event.batch_id == null ? addTokens(prevStage.tokens, tokens) : prevStage.tokens,
      }
      const prevPage = current.pageStats[event.page] ?? emptyPageTelemetry(event.page)
      const nextPage: PageTelemetry = {
        ...prevPage,
        elapsedMs: prevPage.elapsedMs + elapsedMs,
        peakRamBytes: maxOpt(prevPage.peakRamBytes, resources?.ram_bytes),
        peakVramBytes: maxOpt(prevPage.peakVramBytes, resources?.vram_bytes),
        tokens: addTokens(prevPage.tokens, tokens),
        stages: {
          ...prevPage.stages,
          [event.stage]: {
            state: skipped ? 'skipped' : 'done',
            startedAt: activeEntry?.startedAt ?? Math.max(0, now - elapsedMs),
            endedAt: now,
            elapsedMs,
            queueWaitMs,
            inferenceMs,
            batchId: event.batch_id ?? null,
            tokens,
            resources,
            error: null,
          },
        },
      }
      return {
        ...current,
        completed: current.completed + 1,
        active,
        stageStats: { ...current.stageStats, [event.stage]: nextStage },
        pageStats: { ...current.pageStats, [event.page]: nextPage },
        peakRamBytes: maxOpt(current.peakRamBytes, resources?.ram_bytes),
        peakVramBytes: maxOpt(current.peakVramBytes, resources?.vram_bytes),
        tokens: event.batch_id == null ? addTokens(current.tokens, tokens) : current.tokens,
      }
    }
    case 'failed': {
      const key = `${event.page}:${event.stage}`
      const activeEntry = current.active[key]
      const active = { ...current.active }
      delete active[key]
      const elapsedMs = event.elapsed_ms ?? 0
      const prevStage = current.stageStats[event.stage] ?? emptyStageTelemetry(current.pages.length)
      const nextStage: StageTelemetry = {
        ...prevStage,
        failed: prevStage.failed + 1,
        active: Math.max(0, prevStage.active - (activeEntry ? 1 : 0)),
        retrying: null,
        elapsedMs: prevStage.elapsedMs + elapsedMs,
      }
      const prevPage = current.pageStats[event.page] ?? emptyPageTelemetry(event.page)
      const nextPage: PageTelemetry = {
        ...prevPage,
        elapsedMs: prevPage.elapsedMs + elapsedMs,
        stages: {
          ...prevPage.stages,
          [event.stage]: {
            state: 'failed',
            startedAt: activeEntry?.startedAt ?? Math.max(0, now - elapsedMs),
            endedAt: now,
            elapsedMs,
            queueWaitMs: 0,
            inferenceMs: 0,
            batchId: event.batch_id ?? null,
            tokens: null,
            resources: null,
            error: event.reason,
          },
        },
      }
      const batches =
        event.batch_id != null
          ? current.batches.map((batch) =>
              batch.batchId === event.batch_id && batch.state !== 'split'
                ? { ...batch, state: 'failed' as const }
                : batch,
            )
          : current.batches
      return {
        ...failed(current, event),
        completed: current.completed + 1,
        active,
        batches,
        stageStats: { ...current.stageStats, [event.stage]: nextStage },
        pageStats: { ...current.pageStats, [event.page]: nextPage },
      }
    }
    case 'stage_failed': {
      const active = { ...current.active }
      for (const [key, entry] of Object.entries(active)) {
        if (entry.stage === event.stage) delete active[key]
      }
      const prevStage = current.stageStats[event.stage] ?? emptyStageTelemetry(current.pages.length)
      const nextStage: StageTelemetry = {
        ...prevStage,
        active: 0,
        halted: true,
        error: event.reason,
        retrying: null,
      }
      return {
        ...failed(current, event),
        active,
        haltedSteps: current.haltedSteps + event.dropped_steps,
        stageStats: { ...current.stageStats, [event.stage]: nextStage },
      }
    }
    case 'stage_retrying': {
      const prevStage = current.stageStats[event.stage] ?? emptyStageTelemetry(current.pages.length)
      const nextStage: StageTelemetry = {
        ...prevStage,
        retrying: {
          attempt: event.attempt,
          status: event.status ?? null,
          retryAt: event.retry_at_ms,
          waitMs: event.wait_ms,
          reason: event.reason,
        },
      }
      return {
        ...current,
        stageStats: { ...current.stageStats, [event.stage]: nextStage },
      }
    }
    case 'stage_retried': {
      const prevStage = current.stageStats[event.stage] ?? emptyStageTelemetry(current.pages.length)
      const nextStage: StageTelemetry = {
        ...prevStage,
        failed: Math.max(0, prevStage.failed - event.retried_failed),
        halted: false,
        error: null,
        retrying: null,
      }
      const stageStats: Partial<Record<Stage, StageTelemetry>> = {
        ...current.stageStats,
        [event.stage]: nextStage,
      }
      const pageStats: Record<string, PageTelemetry> = { ...current.pageStats }
      for (const pageId of event.pages) {
        const stat = pageStats[pageId]
        if (!stat) continue
        if (stat.stages[event.stage]?.state === 'failed') {
          const stages = { ...stat.stages }
          delete stages[event.stage]
          pageStats[pageId] = { ...stat, stages }
        }
      }
      const remainingFailedSet = new Set<PageId>()
      const remainingFailedStages = new Set<Stage>()
      let fallbackError: string | null = null
      for (const [pageId, stat] of Object.entries(pageStats)) {
        for (const stage of pipelineStages) {
          const step = stat.stages[stage]
          if (step?.state === 'failed') {
            remainingFailedSet.add(pageId)
            remainingFailedStages.add(stage)
            if (step.error) fallbackError = step.error
          }
        }
      }
      const failedPages = current.failed.filter((id) => remainingFailedSet.has(id))
      for (const id of remainingFailedSet) {
        if (!failedPages.includes(id)) failedPages.push(id)
      }
      const haltedError =
        Object.values(stageStats).find((stat) => stat?.halted && stat.error)?.error ?? null
      return {
        ...current,
        completed: Math.max(0, current.completed - event.retried_failed),
        haltedSteps: Math.max(0, current.haltedSteps - event.restored_steps),
        failed: failedPages,
        failedStages: pipelineStages.filter((stage) => remainingFailedStages.has(stage)),
        error: haltedError ?? fallbackError,
        stageStats,
        pageStats,
      }
    }
    case 'ended': {
      const { outcome } = event
      const ended = outcome.kind === 'failed' ? failed(current, outcome) : current
      const elapsedMs = event.elapsed_ms ?? Math.max(0, now - current.startedAt)
      // Clear any in-flight stage, batch, and page markers so terminated runs
      // never show stuck pulsing dots or spinning loaders.
      const stageStats: Partial<Record<Stage, StageTelemetry>> = {}
      for (const [stage, stat] of Object.entries(ended.stageStats) as [Stage, StageTelemetry][]) {
        stageStats[stage] =
          stat.active > 0 || stat.retrying !== null ? { ...stat, active: 0, retrying: null } : stat
      }
      const batches = ended.batches.map((batch): BatchTelemetry => {
        if (batch.state !== 'running') return batch
        return {
          ...batch,
          state:
            outcome.kind === 'failed' ? 'failed' : outcome.kind === 'stopped' ? 'stopped' : 'done',
          endedAt: now,
          elapsedMs: Math.max(0, now - batch.startedAt),
        }
      })
      const pageStats: Record<string, PageTelemetry> = {}
      for (const [pageId, stat] of Object.entries(ended.pageStats)) {
        let changed = false
        const stages: Partial<Record<Stage, StepTelemetry>> = {}
        for (const [stage, step] of Object.entries(stat.stages) as [Stage, StepTelemetry][]) {
          if (step.state !== 'running') {
            stages[stage] = step
            continue
          }
          changed = true
          if (outcome.kind === 'failed' && outcome.stage === stage) {
            stages[stage] = {
              ...step,
              state: 'failed',
              endedAt: now,
              elapsedMs: Math.max(0, now - step.startedAt),
              error: step.error ?? outcome.reason,
            }
          } else if (outcome.kind === 'done') {
            stages[stage] = {
              ...step,
              state: 'done',
              endedAt: now,
              elapsedMs: Math.max(0, now - step.startedAt),
            }
          }
          // Interrupted stages on a stopped/aborted run drop back to unrun so
          // retry/resume knows they still need to execute.
        }
        pageStats[pageId] = changed ? { ...stat, stages } : stat
      }
      return {
        ...ended,
        state: ended.failed.length > 0 ? 'failed' : outcome.kind,
        endedAt: now,
        elapsedMs,
        active: {},
        stageStats,
        batches,
        pageStats,
        peakRamBytes: event.peak_ram_bytes ?? current.peakRamBytes,
        peakVramBytes: event.peak_vram_bytes ?? current.peakVramBytes,
        avgCpuPercent: event.avg_cpu_percent ?? current.avgCpuPercent,
        tokens:
          event.tokens && (event.tokens.input > 0 || event.tokens.output > 0)
            ? event.tokens
            : current.tokens,
      }
    }
  }
}

/** Remaining effective step total excluding steps dropped from halted stages. */
export function effectiveJobTotal(job: Job): number {
  return Math.max(job.completed, job.total - job.haltedSteps)
}

/** Estimates remaining milliseconds overall and per stage, accounting for
 * overlapped GPU (detect/recognize/inpaint) and translation lanes. */
export function estimateJobEtaMs(
  job: Job,
  now: number,
): { overallMs: number | null; perStageMs: Partial<Record<Stage, number>> } {
  if (job.state !== 'running') return { overallMs: 0, perStageMs: {} }
  const perStageMs: Partial<Record<Stage, number>> = {}
  const activeList = Object.values(job.active)
  let hasAnyEstimate = false

  for (const stage of job.stages) {
    const stat = job.stageStats[stage]
    if (!stat) continue
    if (stat.halted) continue
    const done = stat.completed + stat.skipped + stat.failed
    const remaining = Math.max(0, stat.total - done)
    if (remaining === 0) {
      perStageMs[stage] = 0
      continue
    }
    const rate = stat.ewmaMs
    if (rate != null && rate > 0) {
      hasAnyEstimate = true
      const activeForStage = activeList.filter((item) => item.stage === stage)
      let inFlightCredit = 0
      const activeBatches = new Map<number, { count: number; startedAt: number }>()
      for (const item of activeForStage) {
        if (item.batchId == null) {
          const spent = Math.max(0, now - item.startedAt)
          inFlightCredit += Math.min(rate * 0.85, spent)
        } else {
          const existing = activeBatches.get(item.batchId)
          if (existing) {
            existing.count += 1
            existing.startedAt = Math.min(existing.startedAt, item.startedAt)
          } else {
            activeBatches.set(item.batchId, { count: 1, startedAt: item.startedAt })
          }
        }
      }
      for (const batch of activeBatches.values()) {
        const spent = Math.max(0, now - batch.startedAt)
        inFlightCredit += Math.min(batch.count * rate * 0.85, spent)
      }
      perStageMs[stage] = Math.max(0, remaining * rate - inFlightCredit)
    }
  }

  if (hasAnyEstimate) {
    const gpuStages: Stage[] = ['detect', 'recognize', 'inpaint']
    let gpuMs = 0
    let gpuKnown = false
    for (const stage of gpuStages) {
      if (perStageMs[stage] != null) {
        gpuMs += perStageMs[stage]!
        gpuKnown = true
      }
    }
    const translateMs = perStageMs.translate
    // When both lanes are active, they overlap; take the critical path max.
    const overallMs =
      gpuKnown && translateMs != null
        ? Math.max(gpuMs, translateMs)
        : gpuKnown
          ? gpuMs
          : (translateMs ?? null)
    return { overallMs, perStageMs }
  }

  // Fallback before per-stage EWMAs warm up: simple linear projection once >= 1 step finishes.
  const activeTotal = effectiveJobTotal(job)
  if (job.completed > 0 && activeTotal > job.completed) {
    const elapsed = Math.max(1, now - job.startedAt)
    const overallMs = (elapsed / job.completed) * (activeTotal - job.completed)
    return { overallMs, perStageMs }
  }
  return { overallMs: null, perStageMs }
}

export function receiveResources(resources: SystemResources): void {
  useKoharuStore.setState({ resources })
}

export function receiveDownload(download: Transfer): void {
  useKoharuStore.setState((state) => {
    const downloads = { ...state.downloads }
    if (download.state === 'Finished') delete downloads[String(download.id)]
    else downloads[String(download.id)] = download
    return { downloads }
  })
}

/** A selection the canvas made. */
export function receiveCanvasSelection(layers: LayerId[]): void {
  useKoharuStore.setState({ selectedLayers: [...new Set(layers)], canvasSelection: layers })
}

export function receivePickedColor(color: string): void {
  useKoharuStore.setState((state) => ({
    picked: { color, serial: (state.picked?.serial ?? 0) + 1 },
  }))
}
