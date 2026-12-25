'use client'

import { useIsMutating, useMutation } from '@tanstack/react-query'
import { openUrl } from '@tauri-apps/plugin-opener'
import {
  BookMarked,
  BookOpen,
  FilePlus2,
  FolderOpen,
  FolderSearch,
  LoaderCircle,
  LocateFixed,
  PenLine,
} from 'lucide-react'
import Image from 'next/image'
import { useEffect, useMemo, useRef, useState, type ComponentProps } from 'react'
import { useTranslation } from 'react-i18next'

import { AboutDialog } from '@/components/app/AboutDialog'
import {
  checkForUpdates,
  hasPendingUpdateOrCommits,
  openVersionHistory,
  useUpdateOverview,
} from '@/components/app/Updater'
import { useMacOS, WindowControls } from '@/components/app/WindowChrome'
import { Choice } from '@/components/controls/Choice'
import { zoomStep } from '@/components/editor/CanvasWorkspace'
import { openExtensionChecker } from '@/components/start/ExtensionChecker'
import { allLayers, removableLayers } from '@/lib/document'
import { useGallery } from '@/lib/gallery'
import {
  projectKey,
  projectsKey,
  queryClient,
  refresh,
  resumePipelineRun,
  retryPipelineRun,
  send,
  undoDeleteProject,
  useCommand,
  useDeletedProjects,
  useImportPages,
  usePage,
  usePaste,
  usePreferences,
  useProject,
  useSavePreferences,
  type ProjectView,
} from '@/lib/queries'
import { applyDefaultStyles, deleteSelection } from '@/lib/scene'
import { useKeyboard, useShortcut, type Shortcut } from '@/lib/shortcuts'
import {
  jobHasHaltedStage,
  pipelineStages,
  resumePlanForJobs,
  retryPlanForJobs,
  untranslatedPageIds,
  useKoharuStore,
} from '@/lib/store'
import {
  commands,
  type ImageFormat,
  type Layer,
  type PageId,
  type Stage,
} from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@koharu/ui/components/dialog'
import {
  Menubar,
  MenubarCheckboxItem,
  MenubarContent,
  MenubarItem,
  MenubarMenu,
  MenubarSeparator,
  MenubarShortcut,
  MenubarSub,
  MenubarSubContent,
  MenubarSubTrigger,
  MenubarTrigger as UiMenubarTrigger,
} from '@koharu/ui/components/menubar'
import { Slider } from '@koharu/ui/components/slider'
import { ToggleGroup, ToggleGroupItem } from '@koharu/ui/components/toggle-group'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'
import { cn } from '@koharu/ui/lib/utils'

export function TitleBar() {
  const { t } = useTranslation()
  const [aboutOpen, setAboutOpen] = useState(false)
  // Kept once asked for, so the dialog closes in place.
  const [exportOptions, setExportOptions] = useState<ExportOptions>()
  const [exportOpen, setExportOpen] = useState(false)
  const askExportOptions = (options: ExportOptions) => {
    setExportOptions(options)
    setExportOpen(true)
  }
  const macOS = useMacOS()
  const project = useProject().data
  const preferences = usePreferences().data
  const savePreferences = useSavePreferences()
  const pageQuery = usePage(Boolean(project))
  const pages = project?.pages ?? []
  const page = project ? (pageQuery.data ?? null) : null
  const activePageId = project?.page ?? page?.id ?? null
  const pageNumber = activePageId
    ? pages.findIndex((candidate) => candidate.id === activePageId) + 1
    : 0
  const history = project?.history
  const original = useKoharuStore((state) => state.original)
  const setOriginal = useKoharuStore((state) => state.setOriginal)
  const rulers = useKoharuStore((state) => state.rulers)
  const setRulers = useKoharuStore((state) => state.setRulers)
  const grid = useKoharuStore((state) => state.grid)
  const setGrid = useKoharuStore((state) => state.setGrid)
  const historyOpen = useKoharuStore((state) => state.historyOpen)
  const setHistoryOpen = useKoharuStore((state) => state.setHistoryOpen)
  const selectedLayers = useKoharuStore((state) => state.selectedLayers)
  const selectLayers = useKoharuStore((state) => state.selectLayers)
  const selectedPages = useKoharuStore((state) => state.selectedPages)
  const selectPages = useKoharuStore((state) => state.selectPages)
  const setSettingsOpen = useKoharuStore((state) => state.setSettingsOpen)
  const settingsOpen = useKoharuStore((state) => state.settingsOpen)
  const reading = useKoharuStore((state) => state.reading)
  const setReading = useKoharuStore((state) => state.setReading)
  const setProjectReadingMode = useKoharuStore((state) => state.setProjectReadingMode)
  const renameProjectReadingMode = useKoharuStore((state) => state.renameProjectReadingMode)
  const updateReading = (next: boolean) => {
    if (project) setProjectReadingMode(project.name, next)
    else setReading(next)
  }
  const [editingTitle, setEditingTitle] = useState(false)
  const [titleDraft, setTitleDraft] = useState('')
  const titleInputRef = useRef<HTMLInputElement>(null)
  const titleEditLockRef = useRef(false)
  const failedTitleDraftRef = useRef<string | null>(null)
  const renameProject = useMutation({
    mutationFn: ({ from, to }: { from: string; to: string }) => commands.renameProject(from, to),
    onSuccess: (_, { from, to }) => {
      failedTitleDraftRef.current = null
      if (from !== to) {
        renameProjectReadingMode(from, to)
        const store = useKoharuStore.getState()
        if (store.reading && !(to in store.projectReadingModes)) {
          store.setProjectReadingMode(to, true)
        }
        useGallery.getState().renameReading(from, to)
        queryClient.setQueryData<ProjectView | null>(projectKey, (current) =>
          current && current.name === from ? { ...current, name: to } : current,
        )
      }
      setEditingTitle(false)
      void refresh(projectsKey).catch(() => undefined)
    },
    onError: (_, { to }) => {
      failedTitleDraftRef.current = to
      titleEditLockRef.current = false
      queueMicrotask(() => {
        titleInputRef.current?.focus()
        titleInputRef.current?.select()
      })
    },
  })
  const projectName = project?.name ?? null
  useEffect(() => {
    setEditingTitle(false)
    failedTitleDraftRef.current = null
  }, [projectName])
  useEffect(() => {
    if (!editingTitle) return
    titleEditLockRef.current = false
    failedTitleDraftRef.current = null
    const input = titleInputRef.current
    if (!input) return
    input.focus()
    input.select()
  }, [editingTitle])
  const startEditingTitle = () => {
    if (!project || renameProject.isPending) return
    setTitleDraft(project.name)
    setEditingTitle(true)
  }
  const cancelEditingTitle = () => {
    titleEditLockRef.current = true
    failedTitleDraftRef.current = null
    setEditingTitle(false)
    setTitleDraft(project?.name ?? '')
  }
  const commitEditingTitle = (fromBlur = false) => {
    if (titleEditLockRef.current || !editingTitle || !project || renameProject.isPending) return
    const next = titleDraft.trim()
    if (!next || next === project.name) {
      titleEditLockRef.current = true
      setEditingTitle(false)
      return
    }
    if (fromBlur && failedTitleDraftRef.current === next) {
      titleEditLockRef.current = true
      setEditingTitle(false)
      return
    }
    titleEditLockRef.current = true
    renameProject.mutate({ from: project.name, to: next })
  }
  const readerBorderless = useKoharuStore((state) => state.readerBorderless)
  const setReaderBorderless = useKoharuStore((state) => state.setReaderBorderless)
  // Narrow primitive signature so normal per-page pipeline progress events do
  // not re-render the entire menubar on every stage tick.
  const jobsMenuKey = useKoharuStore((state) => {
    let running = 0
    let stopped = ''
    let retryable = ''
    for (const job of Object.values(state.jobs)) {
      if (job.state === 'running') {
        running += 1
        if (jobHasHaltedStage(job)) {
          retryable += `${job.id}:${job.failed.length}:${job.haltedSteps},`
        }
      } else if (job.state === 'stopped') {
        stopped += `${job.id}:${job.completed}/${job.total},`
      } else if (job.state === 'failed') {
        retryable += `${job.id}:${job.failed.length},`
      }
    }
    return `${running}|${stopped}|${retryable}`
  })
  const fitWidth = useKoharuStore((state) => Boolean(state.camera?.fit_width))
  const hasActiveRuns = !jobsMenuKey.startsWith('0|')
  const { retryPlan, resumePlan } = useMemo(() => {
    void jobsMenuKey
    const allJobs = Object.values(useKoharuStore.getState().jobs)
    const validPageIds = new Set((project?.pages ?? []).map((p) => p.id))
    return {
      retryPlan: retryPlanForJobs(allJobs, validPageIds),
      resumePlan: resumePlanForJobs(allJobs, validPageIds),
    }
  }, [jobsMenuKey, project?.pages])
  const untranslatedPages = untranslatedPageIds(pages, pipelineStages)
  const selectedBlocks = (page?.layers ?? [])
    .flatMap(function flatten(layer: Layer): Layer[] {
      return [layer, ...(layer.children ?? []).flatMap(flatten)]
    })
    .filter((layer) => layer.kind === 'block' && selectedLayers.includes(layer.id))
    .map((layer) => layer.id)
  const editScrollPages = useKoharuStore((state) => state.editScrollPages)
  const setEditScrollPages = useKoharuStore((state) => state.setEditScrollPages)
  // Undo, Redo, Select All Layers and Delete act on the editor's page, Paste shows the page it
  // adds there, and the View menu changes how the editor shows it, so, as their shortcuts, only
  // while it shows. The reader draws its pages on the same canvas, fit and as they are.
  const editing = !settingsOpen && !reading
  const deletedProjects = useDeletedProjects(project === null && !settingsOpen).data
  const canUndoEditor = Boolean(editing && history && history.current > 0)
  const canUndoProjectDelete =
    project === null && !settingsOpen && (deletedProjects?.length ?? 0) > 0
  const borderlessReading = Boolean(project && !settingsOpen && reading && readerBorderless)
  const [topRevealed, setTopRevealed] = useState(false)
  const [headerHovered, setHeaderHovered] = useState(false)
  const [headerFocused, setHeaderFocused] = useState(false)
  const [openMenus, setOpenMenus] = useState<Record<string, boolean>>({})
  const menuOpenChange = (name: string) => (open: boolean) =>
    setOpenMenus((current) => (current[name] === open ? current : { ...current, [name]: open }))
  const hasOpenMenu = Object.values(openMenus).some(Boolean)

  useEffect(() => {
    if (!borderlessReading) {
      setTopRevealed(false)
      setHeaderHovered(false)
      setHeaderFocused(false)
      return
    }
    const handlePointerMove = (event: PointerEvent) => {
      if (event.clientY <= 16) setTopRevealed(true)
      else if (event.clientY > 48) setTopRevealed(false)
    }
    const handlePointerLeave = () => setTopRevealed(false)
    window.addEventListener('pointermove', handlePointerMove)
    document.documentElement.addEventListener('pointerleave', handlePointerLeave)
    return () => {
      window.removeEventListener('pointermove', handlePointerMove)
      document.documentElement.removeEventListener('pointerleave', handlePointerLeave)
    }
  }, [borderlessReading])

  const titleBarVisible =
    !borderlessReading ||
    topRevealed ||
    headerHovered ||
    headerFocused ||
    hasOpenMenu ||
    editingTitle ||
    aboutOpen ||
    exportOpen
  const controlsHiddenRef = useRef(false)
  useEffect(() => {
    const shouldHide = !titleBarVisible
    if (shouldHide === controlsHiddenRef.current) return
    controlsHiddenRef.current = shouldHide
    send(commands.setWindowControlsVisible, !shouldHide)
  }, [titleBarVisible])
  useEffect(
    () => () => {
      if (controlsHiddenRef.current) {
        controlsHiddenRef.current = false
        send(commands.setWindowControlsVisible, true)
      }
    },
    [],
  )
  const { importPages, importing } = useImportPages()
  const paste = usePaste()
  const updateOverview = useUpdateOverview()
  const hasUpdateIndicator = hasPendingUpdateOrCommits(updateOverview)
  const updateCheck = useMutation({ mutationFn: () => checkForUpdates(true) })
  const exportable = pages.map(({ id }) => id).filter((id) => selectedPages.includes(id))
  const stepPage = (delta: -1 | 1) => {
    const next = pages[pageNumber - 1 + delta]
    if (!next) return
    selectPages([next.id])
    selectLayers([])
    send(commands.show, next.id, null)
  }
  useShortcut('newWindow', () => send(commands.newWindow, null), { preventDefault: true })

  return (
    <>
      <header
        data-tauri-drag-region='deep'
        data-borderless={borderlessReading ? 'true' : undefined}
        data-visible={titleBarVisible ? 'true' : 'false'}
        data-liquid-glass={borderlessReading && titleBarVisible ? 'surface' : undefined}
        onPointerEnter={() => borderlessReading && setHeaderHovered(true)}
        onPointerLeave={() => setHeaderHovered(false)}
        onFocusCapture={() => borderlessReading && setHeaderFocused(true)}
        onBlurCapture={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
            setHeaderFocused(false)
          }
        }}
        className={cn(
          'flex h-10 shrink-0 items-center bg-[var(--surface-titlebar)] text-[12px]',
          borderlessReading
            ? cn(
                'liquid-glass-surface absolute inset-x-0 top-0 z-40 border-b border-border/60 shadow-[var(--shadow-floating)] transition-[opacity,transform] duration-150',
                titleBarVisible
                  ? 'translate-y-0 opacity-100'
                  : 'pointer-events-none -translate-y-full opacity-0',
              )
            : 'relative',
        )}
      >
        {macOS ? (
          <div className='w-[84px] shrink-0' />
        ) : (
          <div className='relative z-10 flex h-full w-10 shrink-0 items-center justify-center rounded-br-lg'>
            <Image
              className='pointer-events-none'
              src='/icon.png'
              alt='Koharu'
              width={16}
              height={16}
              draggable={false}
              priority
            />
          </div>
        )}
        <Menubar className='relative z-10 h-full shrink-0 gap-0 border-0 bg-transparent p-0 shadow-none'>
          <MenubarMenu onOpenChange={menuOpenChange('file')}>
            <MenubarTrigger>{t('menu.file')}</MenubarTrigger>
            <MenubarContent>
              <MenubarItem onClick={() => send(commands.newWindow, null)}>
                {t('menu.newWindow')}
                <KeyShortcut shortcut='newWindow' />
              </MenubarItem>
              <MenubarSeparator />
              <MenubarSub>
                <MenubarSubTrigger disabled={!project || importing} aria-busy={importing}>
                  {importing && <LoaderCircle className='animate-spin' aria-hidden='true' />}
                  {importing ? t('navigator.importing') : t('menu.import')}
                </MenubarSubTrigger>
                <MenubarSubContent>
                  <MenubarItem disabled={importing} onClick={() => importPages('files')}>
                    <FilePlus2 />
                    {t('navigator.importFiles')}
                  </MenubarItem>
                  <MenubarItem disabled={importing} onClick={() => importPages('folder')}>
                    <FolderOpen />
                    {t('navigator.importFolder')}
                  </MenubarItem>
                </MenubarSubContent>
              </MenubarSub>
              <ExportMenu
                label='menu.export'
                pages={null}
                disabled={pages.length === 0}
                onOptions={askExportOptions}
              />
              <ExportMenu
                label='menu.exportSelected'
                pages={exportable}
                disabled={exportable.length === 0}
                onOptions={askExportOptions}
              />
              <MenubarSeparator />
              {/* Google Docs' Use my default styles and Save as my default styles: a project keeps
                its own styles, which Preferences' only start. */}
              <MenubarItem
                disabled={!project || !preferences}
                onClick={() =>
                  preferences && send(applyDefaultStyles, preferences.renderer.styles ?? {})
                }
              >
                {t('menu.useDefaultStyles')}
              </MenubarItem>
              <MenubarItem
                disabled={!project || !preferences}
                onClick={() =>
                  project &&
                  preferences &&
                  savePreferences.mutate({
                    ...preferences,
                    renderer: { ...preferences.renderer, styles: project.meta.styles ?? {} },
                  })
                }
              >
                {t('menu.saveDefaultStyles')}
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem
                disabled={!project}
                onClick={() =>
                  project &&
                  send(
                    commands.openInMangayomi,
                    project.name,
                    'read',
                    pageNumber > 0 ? pageNumber - 1 : null,
                  )
                }
              >
                <BookOpen />
                {t('start.readInMangayomi')}
              </MenubarItem>
              <MenubarItem
                disabled={!project}
                onClick={() =>
                  project && send(commands.openInMangayomi, project.name, 'locate', null)
                }
              >
                <LocateFixed />
                {t('start.locateInMangayomi')}
              </MenubarItem>
              <MenubarItem
                disabled={!project}
                onClick={() =>
                  project && send(commands.openInMangayomi, project.name, 'local_source', null)
                }
              >
                <FolderSearch />
                {t('start.showInLocalSource')}
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem
                disabled={!project}
                onClick={() =>
                  project &&
                  send(
                    commands.openInAnymex,
                    project.name,
                    'read',
                    pageNumber > 0 ? pageNumber - 1 : null,
                  )
                }
              >
                <BookMarked />
                {t('start.readInAnymex')}
              </MenubarItem>
              <MenubarItem
                disabled={!project}
                onClick={() => project && send(commands.openInAnymex, project.name, 'locate', null)}
              >
                <LocateFixed />
                {t('start.locateInAnymex')}
              </MenubarItem>
              <MenubarItem
                disabled={!project}
                onClick={() =>
                  project && send(commands.openInAnymex, project.name, 'local_source', null)
                }
              >
                <FolderSearch />
                {t('start.showInAnymexLocal')}
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem disabled={!project} onClick={() => send(commands.close)}>
                {t('menu.closeProject')}
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem onClick={() => setSettingsOpen(true)}>{t('menu.settings')}</MenubarItem>
            </MenubarContent>
          </MenubarMenu>

          <MenubarMenu onOpenChange={menuOpenChange('edit')}>
            <MenubarTrigger>{t('menu.edit')}</MenubarTrigger>
            <MenubarContent>
              <MenubarItem
                disabled={!canUndoEditor && !canUndoProjectDelete}
                onClick={() => {
                  if (canUndoEditor) {
                    send(commands.undo)
                  } else if (canUndoProjectDelete) {
                    send(undoDeleteProject, null)
                  }
                }}
              >
                {canUndoProjectDelete ? t('start.undoDelete') : t('menu.undo')}
                <KeyShortcut shortcut='undo' />
              </MenubarItem>
              <MenubarItem
                disabled={!editing || !history || history.current >= history.steps.length}
                onClick={() => send(commands.redo)}
              >
                {t('menu.redo')}
                <KeyShortcut shortcut='redo' />
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem disabled={!editing || !project || importing} onClick={() => paste.run()}>
                {t('menu.paste')}
                <KeyShortcut shortcut='paste' />
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem
                disabled={!editing || !page}
                onClick={() => selectLayers(allLayers(page?.layers ?? []))}
              >
                {t('menu.selectAllLayers')}
                <KeyShortcut shortcut='selectAll' />
              </MenubarItem>
              <MenubarItem
                disabled={
                  !editing || removableLayers(page?.layers ?? [], selectedLayers).length === 0
                }
                variant='destructive'
                onClick={() => send(deleteSelection, selectedLayers, page?.layers ?? [])}
              >
                {t('menu.delete')}
                <KeyShortcut shortcut='delete' />
              </MenubarItem>
              <MenubarSeparator />
              {/* Frees the GPU, as Photoshop's Edit → Purge frees memory. */}
              <MenubarItem onClick={() => send(commands.unload)}>
                {t('menu.unloadModels')}
              </MenubarItem>
            </MenubarContent>
          </MenubarMenu>

          <MenubarMenu onOpenChange={menuOpenChange('process')}>
            <MenubarTrigger>{t('menu.process')}</MenubarTrigger>
            <MenubarContent className='w-max'>
              <MenubarItem
                disabled={!project || pages.length === 0}
                onClick={() => send(commands.runPipeline, 'project', [...pipelineStages], true)}
              >
                {t('menu.processProject')}
              </MenubarItem>
              <MenubarItem
                disabled={!project || exportable.length === 0}
                onClick={() =>
                  send(commands.runPipeline, { pages: exportable }, [...pipelineStages], true)
                }
              >
                {t('menu.processPages')}
              </MenubarItem>
              <MenubarItem
                disabled={!project || untranslatedPages.length === 0}
                onClick={() =>
                  send(
                    commands.runPipeline,
                    { pages: untranslatedPages },
                    [...pipelineStages],
                    true,
                  )
                }
              >
                {t('menu.processUntranslated', { count: untranslatedPages.length })}
              </MenubarItem>
              <MenubarItem
                disabled={!project || selectedBlocks.length === 0}
                onClick={() =>
                  send(
                    commands.runPipeline,
                    { blocks: selectedBlocks },
                    ['recognize', 'translate'],
                    false,
                  )
                }
              >
                {t('menu.processLayers')}
              </MenubarItem>
              <MenubarSeparator />
              {pipelineStages.map((stage: Stage) => (
                <MenubarItem
                  key={stage}
                  disabled={!project || pages.length === 0}
                  onClick={() => send(commands.runPipeline, 'project', [stage], false)}
                >
                  {t('menu.runPhase', { phase: t(`phase.${stage}`) })}
                </MenubarItem>
              ))}
              <MenubarSeparator />
              <MenubarItem
                disabled={resumePlan.runIds.length === 0}
                onClick={() => {
                  const pageIds = new Set((project?.pages ?? []).map((p) => p.id))
                  const currentJobs = useKoharuStore.getState().jobs
                  for (const id of resumePlan.runIds) {
                    const job = currentJobs[String(id)]
                    const plan = job ? resumePlanForJobs([job], pageIds) : resumePlan
                    resumePipelineRun(id, { pages: plan.pages, stages: plan.stages })
                  }
                }}
              >
                {t('menu.resumeStopped', { count: resumePlan.pages.length })}
              </MenubarItem>
              <MenubarItem
                disabled={retryPlan.runIds.length === 0}
                onClick={() => {
                  for (const id of retryPlan.runIds) retryPipelineRun(id)
                }}
              >
                {t('menu.retryFailed', { count: retryPlan.pages.length })}
              </MenubarItem>
              <MenubarItem
                disabled={!hasActiveRuns}
                variant='destructive'
                onClick={() => send(commands.stopPipeline, null)}
              >
                {t('menu.stopAllRuns')}
              </MenubarItem>
            </MenubarContent>
          </MenubarMenu>

          <MenubarMenu onOpenChange={menuOpenChange('view')}>
            <MenubarTrigger>{t('menu.view')}</MenubarTrigger>
            {/* As wide as its longest item, so a long label and its shortcut keep one line. */}
            <MenubarContent className='w-max'>
              <MenubarItem disabled={!editing || pageNumber <= 1} onClick={() => stepPage(-1)}>
                {t('reader.previous')}
                <KeyShortcut shortcut='previousPage' />
              </MenubarItem>
              <MenubarItem
                disabled={!editing || pageNumber === 0 || pageNumber >= pages.length}
                onClick={() => stepPage(1)}
              >
                {t('reader.next')}
                <KeyShortcut shortcut='nextPage' />
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem disabled={!editing || !page} onClick={() => zoomStep(1)}>
                {t('menu.zoomIn')}
                <KeyShortcut shortcut='zoomIn' />
              </MenubarItem>
              <MenubarItem disabled={!editing || !page} onClick={() => zoomStep(-1)}>
                {t('menu.zoomOut')}
                <KeyShortcut shortcut='zoomOut' />
              </MenubarItem>
              <MenubarItem disabled={!editing || !page} onClick={() => send(commands.fit)}>
                {t('menu.fit')}
                <KeyShortcut shortcut='fit' />
              </MenubarItem>
              <MenubarCheckboxItem
                disabled={!editing || !page}
                checked={fitWidth}
                onCheckedChange={(checked) => send(checked ? commands.fitWidth : commands.fit)}
                closeOnClick
              >
                {t('menu.fitWidth')}
                <KeyShortcut shortcut='fitWidth' />
              </MenubarCheckboxItem>
              <MenubarCheckboxItem
                disabled={!editing || !page}
                checked={editScrollPages}
                onCheckedChange={setEditScrollPages}
                closeOnClick
              >
                {t('menu.continuousPageScroll')}
              </MenubarCheckboxItem>
              <MenubarItem disabled={!editing || !page} onClick={() => send(commands.setZoom, 1)}>
                {t('menu.actualSize')}
                <KeyShortcut shortcut='actualSize' />
              </MenubarItem>
              <MenubarCheckboxItem
                disabled={!editing || !page}
                checked={original}
                onCheckedChange={setOriginal}
                closeOnClick
              >
                {t('menu.original')}
                <KeyShortcut shortcut='original' />
              </MenubarCheckboxItem>
              <MenubarSeparator />
              <MenubarCheckboxItem
                disabled={!editing || !page}
                checked={rulers}
                onCheckedChange={setRulers}
                closeOnClick
              >
                {t('menu.rulers')}
                <KeyShortcut shortcut='rulers' />
              </MenubarCheckboxItem>
              <MenubarCheckboxItem
                disabled={!editing || !page}
                checked={grid.shown}
                onCheckedChange={(shown) => setGrid({ shown })}
                closeOnClick
              >
                {t('menu.grid')}
                <KeyShortcut shortcut='grid' />
              </MenubarCheckboxItem>
              {/* Photoshop snaps to the grid only while it shows. */}
              <MenubarCheckboxItem
                disabled={!editing || !page || !grid.shown}
                checked={grid.snap}
                onCheckedChange={(snap) => setGrid({ snap })}
                closeOnClick
              >
                {t('menu.snapToGrid')}
                <KeyShortcut shortcut='snap' />
              </MenubarCheckboxItem>
              <MenubarSeparator />
              <MenubarCheckboxItem
                disabled={!editing || !page}
                checked={historyOpen}
                onCheckedChange={setHistoryOpen}
                closeOnClick
              >
                {t('menu.history')}
              </MenubarCheckboxItem>
              <MenubarSeparator />
              <MenubarCheckboxItem
                disabled={!project || settingsOpen}
                checked={borderlessReading}
                onCheckedChange={(checked) => {
                  setReaderBorderless(checked)
                  if (checked && !reading) updateReading(true)
                }}
                closeOnClick
              >
                {t('menu.borderlessReading')}
              </MenubarCheckboxItem>
            </MenubarContent>
          </MenubarMenu>

          <MenubarMenu onOpenChange={menuOpenChange('help')}>
            <MenubarTrigger className='gap-1.5'>
              {t('menu.help')}
              {hasUpdateIndicator && (
                <span className='size-1.5 rounded-full bg-primary' aria-hidden='true' />
              )}
            </MenubarTrigger>
            <MenubarContent>
              <MenubarItem
                onClick={() =>
                  void openUrl('https://github.com/koharu-rs/koharu').catch(() => undefined)
                }
              >
                {t('menu.github')}
              </MenubarItem>
              <MenubarItem
                onClick={() => void openUrl('https://discord.gg/mHvHkxGnUY').catch(() => undefined)}
              >
                {t('menu.discord')}
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem
                onClick={() =>
                  void openUrl('https://github.com/sponsors/mayocream').catch(() => undefined)
                }
              >
                {t('menu.donate')}
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem disabled={updateCheck.isPending} onClick={() => updateCheck.mutate()}>
                <span className='flex-1'>{t('menu.checkForUpdates')}</span>
                {hasUpdateIndicator && (
                  <span className='size-1.5 rounded-full bg-primary' aria-hidden='true' />
                )}
              </MenubarItem>
              <MenubarItem onClick={() => openVersionHistory()}>
                {t('menu.versionHistory')}
              </MenubarItem>
              <MenubarItem onClick={() => openExtensionChecker()}>
                {t('menu.extensionChecker')}
              </MenubarItem>
              <MenubarItem onClick={() => setAboutOpen(true)}>{t('menu.about')}</MenubarItem>
            </MenubarContent>
          </MenubarMenu>
        </Menubar>

        <div className='min-w-0 flex-1' />
        <div className='pointer-events-none absolute inset-y-0 left-1/2 flex max-w-[40vw] min-w-16 -translate-x-1/2 items-center justify-center px-3 text-[11px] text-muted-foreground select-none'>
          {project ? (
            <span className='flex min-w-0 items-center'>
              {editingTitle ? (
                <input
                  ref={titleInputRef}
                  type='text'
                  value={titleDraft}
                  disabled={renameProject.isPending}
                  aria-label={t('start.renameTitle')}
                  data-tauri-drag-region='false'
                  style={{ width: `${draftInputCh(titleDraft)}ch` }}
                  className='pointer-events-auto h-6 max-w-[30vw] min-w-24 rounded-md border border-ring/70 bg-[var(--surface-panel)] px-2 text-center text-[11px] font-medium text-foreground ring-2 ring-ring/25 outline-none select-text disabled:opacity-60'
                  onChange={(event) => {
                    titleEditLockRef.current = false
                    failedTitleDraftRef.current = null
                    setTitleDraft(event.target.value)
                  }}
                  onKeyDown={(event) => {
                    if (event.nativeEvent.isComposing) return
                    if (event.key === 'Enter') {
                      event.preventDefault()
                      commitEditingTitle(false)
                    } else if (event.key === 'Escape') {
                      event.preventDefault()
                      event.stopPropagation()
                      cancelEditingTitle()
                    }
                  }}
                  onBlur={() => commitEditingTitle(true)}
                  onDoubleClick={(event) => event.stopPropagation()}
                />
              ) : (
                <span
                  data-testid='titlebar-project-title'
                  data-tauri-drag-region='false'
                  title={t('menu.doubleClickToRename')}
                  onDoubleClick={(event) => {
                    event.preventDefault()
                    event.stopPropagation()
                    startEditingTitle()
                  }}
                  className='pointer-events-auto cursor-text truncate rounded-md px-1.5 py-0.5 font-medium text-foreground transition-colors hover:bg-foreground/[0.06]'
                >
                  {project.name}
                </span>
              )}
              {page && (
                <span className='shrink-0 whitespace-nowrap'>
                  <span className='mx-1.5'>/</span>
                  <span>{t('navigator.pageNumber', { number: pageNumber })}</span>
                </span>
              )}
            </span>
          ) : (
            <span>Koharu</span>
          )}
        </div>

        {project && !settingsOpen && (
          <div className='relative z-10 mr-2.5 flex shrink-0 items-center gap-1'>
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    type='button'
                    size='icon-sm'
                    variant='ghost'
                    className='size-7 text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground'
                    aria-label={t('start.locateInMangayomi')}
                    onClick={() => send(commands.openInMangayomi, project.name, 'locate', null)}
                  />
                }
              >
                <LocateFixed className='size-3.5' />
              </TooltipTrigger>
              <TooltipContent side='bottom'>{t('start.locateInMangayomi')}</TooltipContent>
            </Tooltip>
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    type='button'
                    size='icon-sm'
                    variant='ghost'
                    className='size-7 text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground'
                    aria-label={t('start.showInLocalSource')}
                    onClick={() =>
                      send(commands.openInMangayomi, project.name, 'local_source', null)
                    }
                  />
                }
              >
                <FolderSearch className='size-3.5' />
              </TooltipTrigger>
              <TooltipContent side='bottom'>{t('start.showInLocalSource')}</TooltipContent>
            </Tooltip>
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    type='button'
                    size='icon-sm'
                    variant='ghost'
                    className='size-7 text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground'
                    aria-label={t('start.readInMangayomi')}
                    onClick={() =>
                      send(
                        commands.openInMangayomi,
                        project.name,
                        'read',
                        pageNumber > 0 ? pageNumber - 1 : null,
                      )
                    }
                  />
                }
              >
                <BookOpen className='size-3.5' />
              </TooltipTrigger>
              <TooltipContent side='bottom'>{t('start.readInMangayomi')}</TooltipContent>
            </Tooltip>
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    type='button'
                    size='icon-sm'
                    variant='ghost'
                    className='size-7 text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground'
                    aria-label={t('start.readInAnymex')}
                    onClick={() =>
                      send(
                        commands.openInAnymex,
                        project.name,
                        'read',
                        pageNumber > 0 ? pageNumber - 1 : null,
                      )
                    }
                  />
                }
              >
                <BookMarked className='size-3.5' />
              </TooltipTrigger>
              <TooltipContent side='bottom'>{t('start.readInAnymex')}</TooltipContent>
            </Tooltip>
            <ToggleGroup
              value={[reading ? 'read' : 'edit']}
              onValueChange={([next]) => next && updateReading(next === 'read')}
              aria-label={t('reader.mode')}
              spacing={0.5}
              data-liquid-glass={borderlessReading ? undefined : 'control'}
              className={cn(
                'h-7 rounded-full border p-0.5',
                borderlessReading
                  ? 'border-border/60 bg-foreground/[0.08]'
                  : 'liquid-glass-control border-input bg-background',
              )}
            >
              {(
                [
                  ['read', BookOpen, t('reader.read')],
                  ['edit', PenLine, t('reader.edit')],
                ] as const
              ).map(([value, Icon, label]) => (
                <ToggleGroupItem
                  key={value}
                  value={value}
                  className='h-full gap-1 rounded-full px-2.5 text-[10px] text-muted-foreground hover:bg-foreground/[0.06] aria-pressed:bg-primary aria-pressed:text-primary-foreground hover:aria-pressed:bg-primary/90'
                >
                  <Icon className='size-3' />
                  {label}
                </ToggleGroupItem>
              ))}
            </ToggleGroup>
          </div>
        )}
        {!macOS && <WindowControls />}
      </header>
      <AboutDialog open={aboutOpen} onOpenChange={setAboutOpen} />
      {exportOptions && (
        <ExportDialog options={exportOptions} open={exportOpen} onOpenChange={setExportOpen} />
      )}
    </>
  )
}

type ExportLabel = 'menu.export' | 'menu.exportSelected'

/** An export whose options its dialog asks for. */
type ExportOptions = {
  label: ExportLabel
  pages: PageId[] | null
  format: 'jpeg' | 'webp' | 'avif' | 'jxl' | 'cbz'
}

const imageNames = { png: 'PNG', jpeg: 'JPEG', webp: 'WebP', avif: 'AVIF', jxl: 'JPEG XL' } as const

/** Runs an export under `label`. */
function useExport(label: ExportLabel) {
  return useCommand(['export', label], commands.export, label)
}

/** The formats the pages go out in, all of them when `pages` is null. JPEG, WebP, AVIF, JPEG XL,
 * and CBZ ask for their options first. One export runs at a time. */
function ExportMenu({
  label,
  pages,
  disabled,
  onOptions,
}: {
  label: ExportLabel
  pages: PageId[] | null
  disabled: boolean
  onOptions: (options: ExportOptions) => void
}) {
  const { t } = useTranslation()
  const { run, busy } = useExport(label)
  const exporting = useIsMutating({ mutationKey: ['export'] }) > 0
  const formats = [
    ['PNG', () => run(pages, { images: 'png' })],
    ['JPEG', () => onOptions({ label, pages, format: 'jpeg' })],
    ['WebP', () => onOptions({ label, pages, format: 'webp' })],
    ['AVIF', () => onOptions({ label, pages, format: 'avif' })],
    ['JPEG XL', () => onOptions({ label, pages, format: 'jxl' })],
    [
      'PSD',
      () =>
        run(pages, {
          psd: {
            background: t('psd.background'),
            cleanup: t('psd.cleanup'),
            outline: t('psd.outline'),
          },
        }),
    ],
    ['CBZ', () => onOptions({ label, pages, format: 'cbz' })],
    ['PDF', () => run(pages, 'pdf')],
  ] as const

  return (
    <MenubarSub>
      <MenubarSubTrigger disabled={disabled || exporting} aria-busy={busy}>
        {busy && <LoaderCircle className='animate-spin' aria-hidden='true' />}
        {t(label)}
      </MenubarSubTrigger>
      <MenubarSubContent>
        {formats.map(([name, choose]) => (
          <MenubarItem key={name} disabled={exporting} onClick={choose}>
            {name}…
          </MenubarItem>
        ))}
      </MenubarSubContent>
    </MenubarSub>
  )
}

/** An export's options before its destination, as Photoshop's Export As asks for them: a CBZ's
 * image format, and the quality of a format that loses some, where JPEG XL's 100 is lossless. They
 * stay as last set while the app runs. */
function ExportDialog({
  options,
  open,
  onOpenChange,
}: {
  options: ExportOptions
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  const { t } = useTranslation()
  const { run } = useExport(options.label)
  const cbz = useKoharuStore((state) => state.exportCbzFormat)
  const setCbz = useKoharuStore((state) => state.setExportCbzFormat)
  const quality = useKoharuStore((state) => state.exportQuality)
  const setQuality = useKoharuStore((state) => state.setExportQuality)
  const image = options.format === 'cbz' ? cbz : options.format
  const format: ImageFormat =
    image === 'png'
      ? 'png'
      : image === 'jpeg'
        ? { jpeg: { quality } }
        : image === 'webp'
          ? { webp: { quality } }
          : image === 'avif'
            ? { avif: { quality } }
            : { jxl: { quality } }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className='sm:max-w-xs'>
        <DialogHeader>
          <DialogTitle>
            {t('export.title', {
              format: options.format === 'cbz' ? 'CBZ' : imageNames[options.format],
            })}
          </DialogTitle>
        </DialogHeader>
        <div className='grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-4 gap-y-3 text-[12px]'>
          {options.format === 'cbz' && (
            <>
              <span className='text-muted-foreground'>{t('export.imageFormat')}</span>
              <Choice
                value={cbz}
                choices={imageNames}
                label={t('export.imageFormat')}
                onChange={setCbz}
              />
            </>
          )}
          {image !== 'png' && (
            <>
              <span className='text-muted-foreground'>{t('export.quality')}</span>
              <div className='flex min-w-0 items-center gap-3'>
                <Slider
                  aria-label={t('export.quality')}
                  min={1}
                  max={100}
                  step={1}
                  value={quality}
                  onValueChange={setQuality}
                />
                <span className='w-6 shrink-0 text-right tabular-nums'>{quality}</span>
              </div>
            </>
          )}
        </div>
        <DialogFooter>
          <Button variant='outline' onClick={() => onOpenChange(false)}>
            {t('common.cancel')}
          </Button>
          <Button
            onClick={() => {
              onOpenChange(false)
              run(options.pages, options.format === 'cbz' ? { cbz: format } : { images: format })
            }}
          >
            {t('export.export')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

/** A shortcut's key as the user set it, named by what the user's layout types on it; the menu
 * mounts it as it opens, which reads the layout again. */
function KeyShortcut({ shortcut }: { shortcut: Shortcut }) {
  return <MenubarShortcut>{useKeyboard().label(shortcut)}</MenubarShortcut>
}

function MenubarTrigger({ className, ...props }: ComponentProps<typeof UiMenubarTrigger>) {
  return (
    <UiMenubarTrigger
      className={cn(
        'h-6 px-1.5 text-[11px] text-muted-foreground transition-colors hover:bg-primary/10 hover:text-muted-foreground aria-expanded:bg-primary/10 aria-expanded:text-muted-foreground',
        className,
      )}
      {...props}
    />
  )
}

function draftInputCh(text: string): number {
  let width = 0
  for (const ch of text) {
    width += (ch.codePointAt(0) ?? 0) > 0xff ? 2 : 1
  }
  return Math.min(Math.max(width + 4, 12), 44)
}
