'use client'

import { useMutation } from '@tanstack/react-query'
import { useVirtualizer } from '@tanstack/react-virtual'
import {
  AppWindow,
  BookMarked,
  BookOpen,
  Check,
  ChevronDown,
  Copy,
  ExternalLink,
  Folder,
  FolderOpen,
  FolderPlus,
  FolderSearch,
  History,
  ImageUp,
  Library,
  LocateFixed,
  Minus,
  PackageCheck,
  Pencil,
  Plus,
  Settings,
  Trash2,
  Undo2,
} from 'lucide-react'
import { useMemo, useRef, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import { DropOverlay, useFileDrop } from '@/components/controls/DropOverlay'
import { ListSearch } from '@/components/controls/PickerSearch'
import { formatBytes } from '@/components/editor/ResourceMonitor'
import { ExtensionChecker } from '@/components/start/ExtensionChecker'
import { Gallery } from '@/components/start/Gallery'
import { useGallery } from '@/lib/gallery'
import {
  deleteProjectWithUndo,
  pageKey,
  projectKey,
  projectsKey,
  purgeDeletedProjectIds,
  purgeDeletedProjects,
  refresh,
  restoreDeletedProjects,
  send,
  undoDeleteProject,
  useDeletedProjects,
  useProjects,
} from '@/lib/queries'
import { useShortcut } from '@/lib/shortcuts'
import { useKoharuStore } from '@/lib/store'
import {
  commands,
  type DeletedProject,
  type MangayomiAction,
  type ProjectSummary,
  type StartImportSource,
} from '@koharu/ipc/protocol'
import { Button, buttonVariants } from '@koharu/ui/components/button'
import { Checkbox } from '@koharu/ui/components/checkbox'
import { useComboboxFilter } from '@koharu/ui/components/combobox'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger,
} from '@koharu/ui/components/context-menu'
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@koharu/ui/components/dialog'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@koharu/ui/components/dropdown-menu'
import { Input } from '@koharu/ui/components/input'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { ToggleGroup, ToggleGroupItem } from '@koharu/ui/components/toggle-group'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'
import { cn } from '@koharu/ui/lib/utils'

type ProjectStatus = 'not-processed' | 'in-progress' | 'completed'
type ProjectFilter =
  | 'all'
  | 'in-progress'
  | 'completed'
  | 'not-processed'
  | 'not-exported'
  | 'exported'
type ProjectSort = 'recent' | 'name-asc' | 'name-desc' | 'pages-desc' | 'progress-desc'

const emptyProjects: ProjectSummary[] = []
const emptyDeletedProjects: DeletedProject[] = []

function projectStatus(project: ProjectSummary): ProjectStatus {
  if (
    project.pages === 0 ||
    (project.processedPages === 0 && project.totalTexts === 0 && project.translatedTexts === 0)
  ) {
    return 'not-processed'
  }
  if (
    project.pages > 0 &&
    project.completedPages >= project.pages &&
    (project.totalTexts === 0
      ? project.processedPages >= project.pages
      : project.translatedTexts >= project.totalTexts)
  ) {
    return 'completed'
  }
  return 'in-progress'
}

function projectProgressRatio(project: ProjectSummary): number {
  if (project.pages <= 0) return -1
  if (project.totalTexts > 0) return project.translatedTexts / project.totalTexts
  return project.completedPages / project.pages
}

function formatRelativeTime(
  timestampMs: number,
  locale: string,
  t: (key: string, options?: Record<string, unknown>) => string,
  justNowKey: string,
  formattedKey: string,
): string | null {
  if (!Number.isFinite(timestampMs) || timestampMs <= 0) return null
  const diffSeconds = Math.round((timestampMs - Date.now()) / 1000)
  const absSeconds = Math.abs(diffSeconds)
  if (absSeconds < 45) return t(justNowKey)
  const rtf = new Intl.RelativeTimeFormat(locale, { numeric: 'auto' })
  let relative: string
  if (absSeconds < 3600) {
    relative = rtf.format(Math.round(diffSeconds / 60), 'minute')
  } else if (absSeconds < 86400) {
    relative = rtf.format(Math.round(diffSeconds / 3600), 'hour')
  } else if (absSeconds < 86400 * 30) {
    relative = rtf.format(Math.round(diffSeconds / 86400), 'day')
  } else if (absSeconds < 86400 * 365) {
    relative = rtf.format(Math.round(diffSeconds / (86400 * 30)), 'month')
  } else {
    relative = rtf.format(Math.round(diffSeconds / (86400 * 365)), 'year')
  }
  return t(formattedKey, { time: relative })
}

function formatModifiedTime(
  modifiedMs: number,
  locale: string,
  t: (key: string, options?: Record<string, unknown>) => string,
): string | null {
  return formatRelativeTime(modifiedMs, locale, t, 'start.modifiedJustNow', 'start.modified')
}

export function StartView() {
  const { t, i18n } = useTranslation()
  const setSettingsOpen = useKoharuStore((state) => state.setSettingsOpen)
  const galleryOpen = useKoharuStore((state) => state.galleryOpen)
  const setGalleryOpen = useKoharuStore((state) => state.setGalleryOpen)
  const setReading = useKoharuStore((state) => state.setReading)
  const renameProjectReadingMode = useKoharuStore((state) => state.renameProjectReadingMode)
  const list = useProjects()
  const projects = list.data ?? emptyProjects
  const deletedList = useDeletedProjects()
  const deletedProjects = deletedList.data ?? emptyDeletedProjects
  const latestDeleted = deletedProjects[0] ?? null
  const [query, setQuery] = useState('')
  const [extensionsOpen, setExtensionsOpen] = useState(false)
  const [deleteHistoryOpen, setDeleteHistoryOpen] = useState(false)
  const [statusFilter, setStatusFilter] = useState<ProjectFilter>('all')
  const [sort, setSort] = useState<ProjectSort>('recent')
  const filter = useComboboxFilter()
  const matches = useMemo(() => {
    const filtered = projects.filter((project) => {
      if (!filter.contains(project.name, query)) return false
      const status = projectStatus(project)
      switch (statusFilter) {
        case 'all':
          return true
        case 'in-progress':
          return status === 'in-progress'
        case 'completed':
          return status === 'completed'
        case 'not-processed':
          return status === 'not-processed'
        case 'not-exported':
          return !project.exported
        case 'exported':
          return project.exported
      }
    })
    return [...filtered].sort((a, b) => {
      switch (sort) {
        case 'recent':
          return (
            b.modifiedMs - a.modifiedMs ||
            a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' })
          )
        case 'name-asc':
          return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' })
        case 'name-desc':
          return b.name.localeCompare(a.name, undefined, { numeric: true, sensitivity: 'base' })
        case 'pages-desc':
          return (
            b.pages - a.pages ||
            b.modifiedMs - a.modifiedMs ||
            a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' })
          )
        case 'progress-desc':
          return (
            projectProgressRatio(b) - projectProgressRatio(a) ||
            b.completedPages - a.completedPages ||
            b.modifiedMs - a.modifiedMs
          )
      }
    })
  }, [filter, projects, query, sort, statusFilter])
  const [name, setName] = useState('')
  const [projectToRename, setProjectToRename] = useState<string | null>(null)
  const [renameValue, setRenameValue] = useState('')
  const dropping = useMutation({
    mutationFn: (paths: string[]) => commands.openPaths(paths),
    onMutate: () => setReading(false),
    onSuccess: () => refresh(projectsKey, projectKey, pageKey),
  })
  const { dragging, count: dropCount } = useFileDrop((paths) => {
    if (!dropping.isPending) dropping.mutate(paths)
  }, !galleryOpen && !extensionsOpen)
  const creation = useMutation({
    mutationFn: (projectName: string) => commands.create(projectName),
    onMutate: () => setReading(false),
    onSuccess: async () => {
      await refresh(projectKey, pageKey)
      setName('')
    },
  })
  const importing = useMutation({
    mutationFn: (source: StartImportSource) =>
      commands.createFromImport(source, name.trim() || null),
    onMutate: () => setReading(false),
    onSuccess: async (imported) => {
      if (!imported) return
      await refresh(projectsKey, projectKey, pageKey)
      setName('')
    },
  })
  const opening = useMutation({
    mutationFn: (projectName: string) => commands.open(projectName),
    onMutate: (projectName) =>
      setReading(Boolean(useKoharuStore.getState().projectReadingModes[projectName])),
    onSuccess: () => refresh(projectsKey, projectKey, pageKey),
  })
  const openingInNewWindow = useMutation({
    mutationFn: (projectName: string) => commands.newWindow(projectName),
    onSuccess: () => refresh(projectsKey),
  })
  const deletion = useMutation({
    mutationFn: (projectName: string) => deleteProjectWithUndo(projectName),
  })
  const undoingDelete = useMutation({
    mutationFn: (id: string | null) => undoDeleteProject(id),
  })
  const restoringMany = useMutation({
    mutationFn: (ids: string[]) => restoreDeletedProjects(ids),
  })
  const purgingDelete = useMutation({
    mutationFn: (id: string | null) => purgeDeletedProjects(id),
  })
  const purgingMany = useMutation({
    mutationFn: (ids: string[]) => purgeDeletedProjectIds(ids),
  })
  const renaming = useMutation({
    mutationFn: ({ from, to }: { from: string; to: string }) => commands.renameProject(from, to),
    onSuccess: async (_, { from, to }) => {
      renameProjectReadingMode(from, to)
      useGallery.getState().renameReading(from, to)
      await refresh(projectsKey)
      setProjectToRename(null)
      setRenameValue('')
    },
  })
  const duplicating = useMutation({
    mutationFn: (projectName: string) => commands.duplicateProject(projectName, null),
    onSuccess: () => refresh(projectsKey),
  })
  const reveal = (projectName: string | null) => send(commands.revealProject, projectName)
  const mangayomi = useMutation({
    mutationFn: ({ name, action }: { name: string; action: MangayomiAction }) =>
      commands.openInMangayomi(name, action, null),
    onSuccess: () => refresh(projectsKey),
  })
  const openInMangayomi = (projectName: string, action: MangayomiAction) =>
    mangayomi.mutate({ name: projectName, action })
  const anymex = useMutation({
    mutationFn: ({ name, action }: { name: string; action: MangayomiAction }) =>
      commands.openInAnymex(name, action, null),
    onSuccess: () => refresh(projectsKey),
  })
  const openInAnymex = (projectName: string, action: MangayomiAction) =>
    anymex.mutate({ name: projectName, action })
  const beginRename = (projectName: string) => {
    setProjectToRename(projectName)
    setRenameValue(projectName)
  }
  const submitRename = (event: FormEvent) => {
    event.preventDefault()
    const next = renameValue.trim()
    if (!projectToRename || !next || busy) return
    if (next === projectToRename) {
      setProjectToRename(null)
      return
    }
    renaming.mutate({ from: projectToRename, to: next })
  }
  const busy =
    list.isPending ||
    creation.isPending ||
    importing.isPending ||
    opening.isPending ||
    openingInNewWindow.isPending ||
    deletion.isPending ||
    undoingDelete.isPending ||
    restoringMany.isPending ||
    purgingDelete.isPending ||
    purgingMany.isPending ||
    renaming.isPending ||
    duplicating.isPending ||
    dropping.isPending

  useShortcut(
    'undo',
    () => {
      undoingDelete.mutate(null)
    },
    {
      enabled:
        !galleryOpen &&
        !extensionsOpen &&
        !deleteHistoryOpen &&
        projectToRename === null &&
        !busy &&
        latestDeleted !== null,
      preventDefault: true,
      enableOnFormTags: ['menuitem'],
      ignoreEventWhen: ({ target }) =>
        target instanceof Element &&
        (target.closest('[role="menu"]') !== null ||
          target.getAttribute('aria-expanded') === 'true'),
    },
  )

  const createProject = (event: FormEvent) => {
    event.preventDefault()
    const projectName = name.trim()
    if (projectName && !busy) creation.mutate(projectName)
  }

  const filterChoices: Record<ProjectFilter, string> = {
    all: t('start.filter.all'),
    'in-progress': t('start.filter.inProgress'),
    completed: t('start.filter.completed'),
    'not-processed': t('start.filter.notProcessed'),
    'not-exported': t('start.filter.notExported'),
    exported: t('start.filter.exported'),
  }
  const sortChoices: Record<ProjectSort, string> = {
    recent: t('start.sort.recent'),
    'name-asc': t('start.sort.name-asc'),
    'name-desc': t('start.sort.name-desc'),
    'pages-desc': t('start.sort.pages-desc'),
    'progress-desc': t('start.sort.progress-desc'),
  }
  const hasFilters = query.trim().length > 0 || statusFilter !== 'all'

  return (
    <>
      {/* The page scrolls only in a window too short for the panel, which otherwise fills the
          window, its list scrolling inside it. */}
      <main className='relative min-h-0 flex-1 overflow-y-auto bg-[var(--surface-sheet)]'>
        <DropOverlay
          active={dragging}
          title={
            dropCount > 1 ? t('drop.startTitleMany', { count: dropCount }) : t('drop.startTitle')
          }
          description={t('drop.startDescription')}
        />
        <section
          className='mx-auto flex min-h-full w-full max-w-[960px] flex-col px-6 py-10 sm:px-10 sm:py-14'
          aria-labelledby='start-title'
        >
          <header className='flex items-start justify-between gap-6'>
            <div>
              <h1 id='start-title' className='text-[24px] font-semibold tracking-[-0.03em]'>
                {t('start.title')}
              </h1>
              <p className='mt-1 text-[12px] leading-5 text-muted-foreground'>
                {t('start.description')}
              </p>
            </div>
            <div className='flex shrink-0 items-center gap-2'>
              <ToggleGroup
                value={[extensionsOpen ? 'extensions' : galleryOpen ? 'gallery' : 'projects']}
                onValueChange={([next]) => {
                  if (!next) return
                  setExtensionsOpen(next === 'extensions')
                  setGalleryOpen(next === 'gallery')
                }}
                aria-label={t('start.views')}
                spacing={0.5}
                data-liquid-glass='control'
                className='liquid-glass-control h-8 rounded-full border border-input bg-background p-0.5'
              >
                <ToggleGroupItem
                  value='projects'
                  className='h-full gap-1.5 rounded-full px-3 text-[10px] text-muted-foreground hover:bg-foreground/[0.06] aria-pressed:bg-primary aria-pressed:text-primary-foreground hover:aria-pressed:bg-primary/90'
                >
                  <Folder className='size-3' /> {t('start.projectList')}
                </ToggleGroupItem>
                <ToggleGroupItem
                  value='gallery'
                  className='h-full gap-1.5 rounded-full px-3 text-[10px] text-muted-foreground hover:bg-foreground/[0.06] aria-pressed:bg-primary aria-pressed:text-primary-foreground hover:aria-pressed:bg-primary/90'
                >
                  <Library className='size-3' /> {t('gallery.title')}
                </ToggleGroupItem>
                <ToggleGroupItem
                  value='extensions'
                  className='h-full gap-1.5 rounded-full px-3 text-[10px] text-muted-foreground hover:bg-foreground/[0.06] aria-pressed:bg-primary aria-pressed:text-primary-foreground hover:aria-pressed:bg-primary/90'
                >
                  <PackageCheck className='size-3' /> {t('start.extensions')}
                </ToggleGroupItem>
              </ToggleGroup>
              <Tooltip>
                <TooltipTrigger
                  render={
                    <Button
                      type='button'
                      variant='ghost'
                      size='icon-sm'
                      className='size-8 shrink-0 text-muted-foreground hover:bg-foreground/[0.05] hover:text-foreground'
                      aria-label={t('menu.settings')}
                      onClick={() => setSettingsOpen(true)}
                    />
                  }
                >
                  <Settings className='size-4' />
                </TooltipTrigger>
                <TooltipContent side='bottom'>{t('menu.settings')}</TooltipContent>
              </Tooltip>
            </div>
          </header>

          {/* A 0 px basis, not flex-1's 0 %, which a column of no set height reads as the
              panel's content, so the panel takes the window's height and its list scrolls. */}
          {extensionsOpen ? <ExtensionChecker /> : galleryOpen && <Gallery />}
          <div
            hidden={galleryOpen || extensionsOpen}
            className='mt-7 grid min-h-[390px] grow basis-0 grid-rows-[auto_minmax(0,1fr)] overflow-hidden rounded-2xl border border-border/80 bg-[var(--surface-panel)] md:grid-cols-[300px_minmax(0,1fr)] md:grid-rows-[minmax(0,1fr)]'
          >
            <aside className='flex flex-col border-b border-border/80 bg-[var(--surface-titlebar)]/55 p-6 md:border-r md:border-b-0'>
              <span className='grid size-10 place-items-center rounded-xl bg-accent text-accent-foreground'>
                <FolderPlus className='size-[18px]' />
              </span>
              <h2 className='mt-5 text-[15px] font-semibold tracking-[-0.02em]'>
                {t('start.newProject')}
              </h2>
              <p className='mt-1 max-w-[30ch] text-[11px] leading-[1.6] text-muted-foreground'>
                {t('start.newDescription')}
              </p>

              <form className='mt-6 grid gap-2.5' onSubmit={createProject}>
                <label htmlFor='project-name' className='text-[10px] font-medium text-foreground'>
                  {t('start.projectName')}
                </label>
                <Input
                  id='project-name'
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  placeholder={t('start.projectNamePlaceholder')}
                  aria-label={t('start.projectName')}
                  autoComplete='off'
                  disabled={busy}
                  className='h-9 bg-background text-[11px]'
                />
                <Button
                  type='submit'
                  size='sm'
                  className='h-9 justify-center gap-1.5 text-[11px]'
                  disabled={!name.trim() || busy}
                >
                  <Plus className='size-3.5' />
                  {t('start.create')}
                </Button>
                <DropdownMenu>
                  <DropdownMenuTrigger
                    render={
                      <Button
                        type='button'
                        variant='outline'
                        size='sm'
                        className='h-9 w-full justify-center gap-1.5 text-[11px]'
                        disabled={busy}
                      />
                    }
                  >
                    <ImageUp className='size-3.5' />
                    {importing.isPending
                      ? t('navigator.importingAction')
                      : t('navigator.importAction')}
                    <ChevronDown className='size-3.5 opacity-70' />
                  </DropdownMenuTrigger>
                  <DropdownMenuContent align='start' className='w-(--anchor-width) min-w-44'>
                    <DropdownMenuItem onClick={() => !busy && importing.mutate('files')}>
                      {t('navigator.importFiles')}
                    </DropdownMenuItem>
                    <DropdownMenuItem onClick={() => !busy && importing.mutate('folder')}>
                      {t('navigator.importFolder')}
                    </DropdownMenuItem>
                  </DropdownMenuContent>
                </DropdownMenu>
                <p className='text-[10px] leading-4 text-muted-foreground'>
                  {t('start.importHint')}
                </p>
              </form>

              <p className='mt-auto pt-8 text-[10px] leading-4 text-muted-foreground'>
                {t('start.storageHint')}
              </p>
            </aside>

            <section
              className='flex min-h-[320px] min-w-0 flex-col'
              aria-labelledby='project-list-title'
            >
              <header className='shrink-0 space-y-3 border-b border-border/70 px-5 py-3.5'>
                <div className='flex items-center'>
                  <h2 id='project-list-title' className='text-[12px] font-semibold'>
                    {t('start.yourProjects')}
                  </h2>
                  <span className='ml-2 rounded-full bg-muted px-2 py-0.5 text-[9px] text-muted-foreground tabular-nums'>
                    {hasFilters ? `${matches.length} / ${projects.length}` : projects.length}
                  </span>
                  <div className='ml-auto flex items-center gap-1'>
                    <DeleteHistoryPopover
                      open={deleteHistoryOpen}
                      onOpenChange={setDeleteHistoryOpen}
                      deletedProjects={deletedProjects}
                      locale={i18n.language}
                      busy={busy}
                      onRestoreOne={(id) => !busy && undoingDelete.mutate(id)}
                      onRestoreMany={(ids) => !busy && restoringMany.mutate(ids)}
                      onPurgeOne={(id) => !busy && purgingDelete.mutate(id)}
                      onPurgeMany={(ids) => !busy && purgingMany.mutate(ids)}
                      onPurgeAll={() => !busy && purgingDelete.mutate(null)}
                    />
                    <Tooltip>
                      <TooltipTrigger
                        render={
                          <Button
                            type='button'
                            variant='ghost'
                            size='icon-sm'
                            className='size-7 shrink-0 text-muted-foreground hover:bg-foreground/[0.05] hover:text-foreground'
                            aria-label={t('start.openFolder')}
                            onClick={() => reveal(null)}
                          />
                        }
                      >
                        <FolderOpen className='size-3.5' />
                      </TooltipTrigger>
                      <TooltipContent side='bottom'>{t('start.openFolder')}</TooltipContent>
                    </Tooltip>
                  </div>
                </div>
                {projects.length > 0 && (
                  <div className='flex flex-wrap items-center gap-2'>
                    <ListSearch
                      query={query}
                      label={t('start.search')}
                      className='h-8 min-w-[140px] flex-1 border border-input/70 bg-background/60'
                      onChange={setQuery}
                    />
                    <Choice
                      value={statusFilter}
                      choices={filterChoices}
                      label={t('start.filter.label')}
                      className='h-8 w-36 shrink-0 bg-background/60 text-[11px]'
                      onChange={setStatusFilter}
                    />
                    <Choice
                      value={sort}
                      choices={sortChoices}
                      label={t('start.sort.label')}
                      className='h-8 w-36 shrink-0 bg-background/60 text-[11px]'
                      onChange={setSort}
                    />
                  </div>
                )}
              </header>

              {/* Outside the scroll area, whose content takes only its children's
                  height, so these fill the space under the header; a bottom padding
                  as tall as the header centres them on the whole panel. */}
              {list.isPending ? (
                <p
                  className='grid flex-1 place-items-center pb-14 text-[11px] text-muted-foreground'
                  aria-busy
                >
                  {t('start.loadingProjects')}
                </p>
              ) : projects.length === 0 ? (
                <div
                  className='grid flex-1 place-items-center px-6 pb-14 text-center'
                  role='status'
                >
                  <div>
                    <span className='mx-auto grid size-11 place-items-center rounded-xl bg-muted text-muted-foreground'>
                      <Folder className='size-[18px]' />
                    </span>
                    <p className='mt-3 text-[12px] font-medium'>{t('start.emptyTitle')}</p>
                    <p className='mt-1 text-[10px] leading-4 text-muted-foreground'>
                      {t('start.emptyDescription')}
                    </p>
                  </div>
                </div>
              ) : matches.length === 0 ? (
                <div
                  className='flex flex-1 flex-col items-center justify-center gap-2 px-6 pb-14 text-center text-[11px] text-muted-foreground'
                  role='status'
                >
                  <p>{t('start.noResults')}</p>
                  {hasFilters && (
                    <Button
                      type='button'
                      variant='ghost'
                      size='xs'
                      onClick={() => {
                        setQuery('')
                        setStatusFilter('all')
                      }}
                    >
                      {t('navigator.clearFilter')}
                    </Button>
                  )}
                </div>
              ) : (
                // Anew for each query/filter/sort, so a filtered list starts at its top.
                <ProjectList
                  key={`${query}|${statusFilter}|${sort}`}
                  projects={matches}
                  locale={i18n.language}
                  fetching={list.isFetching}
                  busy={busy}
                  onOpen={(project) => !busy && opening.mutate(project)}
                  onOpenInNewWindow={(project) => !busy && openingInNewWindow.mutate(project)}
                  onReadInMangayomi={(project) => openInMangayomi(project, 'read')}
                  onLocateInMangayomi={(project) => openInMangayomi(project, 'locate')}
                  onShowInLocalSource={(project) => openInMangayomi(project, 'local_source')}
                  onReadInAnymex={(project) => openInAnymex(project, 'read')}
                  onLocateInAnymex={(project) => openInAnymex(project, 'locate')}
                  onShowInAnymexLocal={(project) => openInAnymex(project, 'local_source')}
                  onRename={beginRename}
                  onDuplicate={(project) => !busy && duplicating.mutate(project)}
                  onReveal={(project) => reveal(project)}
                  onDelete={(project) => !busy && deletion.mutate(project)}
                />
              )}
            </section>
          </div>
        </section>
      </main>

      <Dialog
        open={projectToRename !== null}
        onOpenChange={(open) => {
          if (!open && !busy) setProjectToRename(null)
        }}
      >
        <DialogContent className='sm:max-w-xs'>
          <DialogHeader>
            <DialogTitle>{t('start.renameTitle')}</DialogTitle>
          </DialogHeader>
          <form className='grid gap-3' onSubmit={submitRename}>
            <Input
              value={renameValue}
              onChange={(event) => setRenameValue(event.target.value)}
              aria-label={t('start.projectName')}
              autoComplete='off'
              autoFocus
              disabled={busy}
              className='h-9 text-[12px]'
            />
            <DialogFooter>
              <Button
                type='button'
                variant='outline'
                disabled={busy}
                onClick={() => setProjectToRename(null)}
              >
                {t('common.cancel')}
              </Button>
              <Button type='submit' disabled={!renameValue.trim() || busy}>
                {t('start.renameAction')}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </>
  )
}

const rowHeight = 56

/** The projects, each opening on a click. Only the rows in view exist, as a library can hold
 * thousands of projects. */
function ProjectList({
  projects,
  locale,
  fetching,
  busy,
  onOpen,
  onOpenInNewWindow,
  onReadInMangayomi,
  onLocateInMangayomi,
  onShowInLocalSource,
  onReadInAnymex,
  onLocateInAnymex,
  onShowInAnymexLocal,
  onRename,
  onDuplicate,
  onReveal,
  onDelete,
}: {
  projects: ProjectSummary[]
  locale: string
  fetching: boolean
  busy: boolean
  onOpen: (project: string) => void
  onOpenInNewWindow: (project: string) => void
  onReadInMangayomi: (project: string) => void
  onLocateInMangayomi: (project: string) => void
  onShowInLocalSource: (project: string) => void
  onReadInAnymex: (project: string) => void
  onLocateInAnymex: (project: string) => void
  onShowInAnymexLocal: (project: string) => void
  onRename: (project: string) => void
  onDuplicate: (project: string) => void
  onReveal: (project: string) => void
  onDelete: (project: string) => void
}) {
  const { t } = useTranslation()
  const viewport = useRef<HTMLDivElement>(null)
  const virtualizer = useVirtualizer({
    count: projects.length,
    getScrollElement: () => viewport.current,
    getItemKey: (index) => projects[index]?.name ?? index,
    estimateSize: () => rowHeight,
    gap: 2,
    paddingStart: 8,
    paddingEnd: 8,
    overscan: 8,
  })

  return (
    <ScrollArea
      viewportRef={viewport}
      className='min-h-0 flex-1'
      viewportClassName='px-2'
      aria-busy={fetching}
    >
      <ul
        aria-label={t('start.projectList')}
        className='relative'
        style={{ height: virtualizer.getTotalSize() }}
      >
        {virtualizer.getVirtualItems().map((row) => {
          const project = projects[row.index]
          if (project === undefined) return null
          const status = projectStatus(project)
          const modified = formatModifiedTime(project.modifiedMs, locale, t as never)
          const progressText =
            status === 'not-processed'
              ? t('start.status.notProcessed')
              : status === 'completed'
                ? t('start.status.allDone', { count: project.pages })
                : t('start.status.inProgress', {
                    done: project.completedPages,
                    total: project.pages,
                  })
          const exportText = project.exported
            ? t('start.status.exported')
            : status !== 'not-processed'
              ? t('start.status.notExported')
              : null
          const subtitle = [modified, progressText, exportText].filter(Boolean).join(' · ')
          return (
            <li
              key={row.key}
              aria-setsize={projects.length}
              aria-posinset={row.index + 1}
              className='group absolute inset-x-0 top-0 flex h-14 min-w-0 items-center rounded-lg hover:bg-foreground/[0.045]'
              style={{ transform: `translateY(${row.start}px)` }}
            >
              <ContextMenu>
                <ContextMenuTrigger className='flex h-full min-w-0 flex-1 items-center'>
                  <button
                    type='button'
                    className='flex h-full min-w-0 flex-1 items-center gap-3 rounded-lg px-3 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset'
                    onClick={() => onOpen(project.name)}
                    disabled={busy}
                  >
                    <span className='relative grid size-8 shrink-0 place-items-center rounded-lg bg-accent text-accent-foreground'>
                      <Folder className='size-4' />
                      {status === 'completed' && (
                        <span
                          aria-label={t('start.filter.completed')}
                          className='absolute -right-1 -bottom-1 grid size-3.5 place-items-center rounded-full bg-emerald-500 text-white ring-2 ring-[var(--surface-panel)]'
                        >
                          <Check className='size-2.5' strokeWidth={3} />
                        </span>
                      )}
                      {status === 'in-progress' && (
                        <span
                          aria-label={t('start.filter.inProgress')}
                          className='absolute -right-1 -bottom-1 grid size-3.5 place-items-center rounded-full bg-amber-400 text-black ring-2 ring-[var(--surface-panel)]'
                        >
                          <Minus className='size-2.5' strokeWidth={3} />
                        </span>
                      )}
                    </span>
                    <span className='min-w-0 flex-1'>
                      <span className='block truncate text-[11px] font-medium'>{project.name}</span>
                      <span className='mt-0.5 block truncate text-[9px] text-muted-foreground tabular-nums'>
                        {subtitle || t('start.projectKind')}
                      </span>
                    </span>
                  </button>
                </ContextMenuTrigger>
                <ContextMenuContent className='w-auto min-w-36'>
                  <ProjectActions
                    onOpenInNewWindow={() => onOpenInNewWindow(project.name)}
                    onReadInMangayomi={() => onReadInMangayomi(project.name)}
                    onLocateInMangayomi={() => onLocateInMangayomi(project.name)}
                    onShowInLocalSource={() => onShowInLocalSource(project.name)}
                    onReadInAnymex={() => onReadInAnymex(project.name)}
                    onLocateInAnymex={() => onLocateInAnymex(project.name)}
                    onShowInAnymexLocal={() => onShowInAnymexLocal(project.name)}
                    onRename={() => onRename(project.name)}
                    onDuplicate={() => onDuplicate(project.name)}
                    onReveal={() => onReveal(project.name)}
                    onDelete={() => onDelete(project.name)}
                  />
                </ContextMenuContent>
              </ContextMenu>
              <div className='mr-2 flex shrink-0 items-center gap-0.5 opacity-0 group-focus-within:opacity-100 group-hover:opacity-100'>
                <RowActionButton
                  label={t('start.openInNewWindow')}
                  disabled={busy}
                  onClick={() => onOpenInNewWindow(project.name)}
                >
                  <AppWindow strokeWidth={1.5} className='size-3.5' />
                </RowActionButton>
                <RowActionButton
                  label={t('start.readInMangayomi')}
                  disabled={busy}
                  onClick={() => onReadInMangayomi(project.name)}
                >
                  <BookOpen strokeWidth={1.5} className='size-3.5' />
                </RowActionButton>
                <RowActionButton
                  label={t('start.readInAnymex')}
                  disabled={busy}
                  onClick={() => onReadInAnymex(project.name)}
                >
                  <BookMarked strokeWidth={1.5} className='size-3.5' />
                </RowActionButton>
                <RowActionButton
                  label={t('start.locateInMangayomi')}
                  disabled={busy}
                  onClick={() => onLocateInMangayomi(project.name)}
                >
                  <LocateFixed strokeWidth={1.5} className='size-3.5' />
                </RowActionButton>
                <RowActionButton
                  label={t('start.showInLocalSource')}
                  disabled={busy}
                  onClick={() => onShowInLocalSource(project.name)}
                >
                  <FolderSearch strokeWidth={1.5} className='size-3.5' />
                </RowActionButton>
                <RowActionButton
                  label={t('start.renameAction')}
                  disabled={busy}
                  onClick={() => onRename(project.name)}
                >
                  <Pencil strokeWidth={1.5} className='size-3.5' />
                </RowActionButton>
                <RowActionButton
                  label={t('start.duplicateAction')}
                  disabled={busy}
                  onClick={() => onDuplicate(project.name)}
                >
                  <Copy strokeWidth={1.5} className='size-3.5' />
                </RowActionButton>
                <RowActionButton
                  label={t('start.revealAction')}
                  disabled={busy}
                  onClick={() => onReveal(project.name)}
                >
                  <ExternalLink strokeWidth={1.5} className='size-3.5' />
                </RowActionButton>
                <RowActionButton
                  label={t('start.deleteLabel', { name: project.name })}
                  tooltip={t('start.deleteAction')}
                  destructive
                  disabled={busy}
                  onClick={() => onDelete(project.name)}
                >
                  <Trash2 strokeWidth={1.5} className='size-3.5' />
                </RowActionButton>
              </div>
            </li>
          )
        })}
      </ul>
    </ScrollArea>
  )
}

function RowActionButton({
  label,
  tooltip,
  destructive = false,
  disabled,
  onClick,
  children,
}: {
  label: string
  tooltip?: string
  destructive?: boolean
  disabled: boolean
  onClick: () => void
  children: React.ReactNode
}) {
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <Button
            type='button'
            size='icon-sm'
            variant='ghost'
            className={
              destructive
                ? 'size-7 shrink-0 text-muted-foreground hover:bg-destructive/10 hover:text-destructive'
                : 'size-7 shrink-0 text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground'
            }
            aria-label={label}
            disabled={disabled}
            onClick={onClick}
          />
        }
      >
        {children}
      </TooltipTrigger>
      <TooltipContent side='top'>{tooltip ?? label}</TooltipContent>
    </Tooltip>
  )
}

function ProjectActions({
  onOpenInNewWindow,
  onReadInMangayomi,
  onLocateInMangayomi,
  onShowInLocalSource,
  onReadInAnymex,
  onLocateInAnymex,
  onShowInAnymexLocal,
  onRename,
  onDuplicate,
  onReveal,
  onDelete,
}: {
  onOpenInNewWindow: () => void
  onReadInMangayomi: () => void
  onLocateInMangayomi: () => void
  onShowInLocalSource: () => void
  onReadInAnymex: () => void
  onLocateInAnymex: () => void
  onShowInAnymexLocal: () => void
  onRename: () => void
  onDuplicate: () => void
  onReveal: () => void
  onDelete: () => void
}) {
  const { t } = useTranslation()
  return (
    <>
      <ContextMenuItem onClick={onOpenInNewWindow}>
        <AppWindow className='size-3.5' />
        {t('start.openInNewWindow')}
      </ContextMenuItem>
      <ContextMenuItem onClick={onReadInMangayomi}>
        <BookOpen className='size-3.5' />
        {t('start.readInMangayomi')}
      </ContextMenuItem>
      <ContextMenuItem onClick={onLocateInMangayomi}>
        <LocateFixed className='size-3.5' />
        {t('start.locateInMangayomi')}
      </ContextMenuItem>
      <ContextMenuItem onClick={onShowInLocalSource}>
        <FolderSearch className='size-3.5' />
        {t('start.showInLocalSource')}
      </ContextMenuItem>
      <ContextMenuSeparator />
      <ContextMenuItem onClick={onReadInAnymex}>
        <BookMarked className='size-3.5' />
        {t('start.readInAnymex')}
      </ContextMenuItem>
      <ContextMenuItem onClick={onLocateInAnymex}>
        <LocateFixed className='size-3.5' />
        {t('start.locateInAnymex')}
      </ContextMenuItem>
      <ContextMenuItem onClick={onShowInAnymexLocal}>
        <FolderSearch className='size-3.5' />
        {t('start.showInAnymexLocal')}
      </ContextMenuItem>
      <ContextMenuSeparator />
      <ContextMenuItem onClick={onRename}>
        <Pencil className='size-3.5' />
        {t('start.renameAction')}
      </ContextMenuItem>
      <ContextMenuItem onClick={onDuplicate}>
        <Copy className='size-3.5' />
        {t('start.duplicateAction')}
      </ContextMenuItem>
      <ContextMenuItem onClick={onReveal}>
        <ExternalLink className='size-3.5' />
        {t('start.revealAction')}
      </ContextMenuItem>
      <ContextMenuSeparator />
      <ContextMenuItem variant='destructive' onClick={onDelete}>
        <Trash2 className='size-3.5' />
        {t('start.deleteAction')}
      </ContextMenuItem>
    </>
  )
}

function DeleteHistoryPopover({
  open,
  onOpenChange,
  deletedProjects,
  locale,
  busy,
  onRestoreOne,
  onRestoreMany,
  onPurgeOne,
  onPurgeMany,
  onPurgeAll,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
  deletedProjects: DeletedProject[]
  locale: string
  busy: boolean
  onRestoreOne: (id: string) => void
  onRestoreMany: (ids: string[]) => void
  onPurgeOne: (id: string) => void
  onPurgeMany: (ids: string[]) => void
  onPurgeAll: () => void
}) {
  const { t } = useTranslation()
  const filter = useComboboxFilter()
  const [search, setSearch] = useState('')
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [confirmingClear, setConfirmingClear] = useState(false)

  const liveIdSet = useMemo(
    () => new Set(deletedProjects.map((item) => item.id)),
    [deletedProjects],
  )
  const activeSelectedIds = useMemo(
    () => selectedIds.filter((id) => liveIdSet.has(id)),
    [selectedIds, liveIdSet],
  )
  const selectedSet = useMemo(() => new Set(activeSelectedIds), [activeSelectedIds])

  const filtered = useMemo(
    () =>
      search.trim()
        ? deletedProjects.filter((item) => filter.contains(item.name, search))
        : deletedProjects,
    [deletedProjects, filter, search],
  )

  const totalBytes = useMemo(
    () => deletedProjects.reduce((sum, item) => sum + (item.sizeBytes || 0), 0),
    [deletedProjects],
  )

  const hasDeleted = deletedProjects.length > 0
  const showSelection = deletedProjects.length > 1
  const allFilteredSelected =
    filtered.length > 0 && filtered.every((item) => selectedSet.has(item.id))

  const handleOpenChange = (next: boolean) => {
    onOpenChange(next)
    if (!next) {
      setSearch('')
      setSelectedIds([])
      setConfirmingClear(false)
    }
  }

  const toggleItem = (id: string, checked: boolean) => {
    setConfirmingClear(false)
    setSelectedIds((current) => {
      const next = current.filter((existing) => existing !== id && liveIdSet.has(existing))
      if (checked) next.push(id)
      return next
    })
  }

  const toggleAllFiltered = (checked: boolean) => {
    setConfirmingClear(false)
    const filteredIds = filtered.map((item) => item.id)
    setSelectedIds((current) => {
      const preserved = current.filter((id) => liveIdSet.has(id) && !filteredIds.includes(id))
      return checked ? [...preserved, ...filteredIds] : preserved
    })
  }

  return (
    <Popover open={open} onOpenChange={handleOpenChange}>
      <Tooltip>
        <TooltipTrigger
          render={
            <PopoverTrigger
              type='button'
              data-slot='button'
              className={cn(
                buttonVariants({ variant: 'ghost', size: hasDeleted ? 'xs' : 'icon-sm' }),
                'shrink-0 text-muted-foreground hover:bg-foreground/[0.05] hover:text-foreground',
                hasDeleted ? 'h-7 gap-1.5 px-2 text-[10px]' : 'size-7',
              )}
              aria-label={
                hasDeleted
                  ? t('start.deleteHistoryTooltip', { count: deletedProjects.length })
                  : t('start.deleteHistory')
              }
            />
          }
        >
          <History className='size-3.5' />
          {hasDeleted && (
            <>
              <span>{t('start.deleteHistory')}</span>
              <span className='rounded-full bg-muted px-1.5 py-0.5 text-[9px] tabular-nums'>
                {deletedProjects.length}
              </span>
            </>
          )}
        </TooltipTrigger>
        <TooltipContent side='bottom'>
          {hasDeleted
            ? t('start.deleteHistoryTooltip', { count: deletedProjects.length })
            : t('start.deleteHistory')}
        </TooltipContent>
      </Tooltip>

      <PopoverContent
        align='end'
        sideOffset={6}
        className='w-96 max-w-[calc(100vw-2rem)] gap-0 overflow-hidden p-0'
      >
        <header className='flex items-center gap-2 border-b border-border/70 px-3 py-2.5'>
          <div className='flex min-w-0 flex-1 items-center gap-1.5'>
            <span className='truncate text-[11px] font-semibold'>{t('start.deleteHistory')}</span>
            {hasDeleted && (
              <span className='rounded-full bg-muted px-1.5 py-0.5 text-[9px] text-muted-foreground tabular-nums'>
                {deletedProjects.length}
              </span>
            )}
            {totalBytes > 0 && (
              <span className='shrink-0 text-[10px] text-muted-foreground tabular-nums'>
                · {formatBytes(totalBytes)}
              </span>
            )}
          </div>
          {hasDeleted && !confirmingClear && (
            <Button
              type='button'
              variant='ghost'
              size='xs'
              className='h-6 shrink-0 px-2 text-[10px] text-muted-foreground hover:bg-destructive/10 hover:text-destructive'
              disabled={busy}
              onClick={() => setConfirmingClear(true)}
            >
              {t('start.clearDeleteHistory')}
            </Button>
          )}
        </header>

        {deletedProjects.length >= 6 && (
          <div className='border-b border-border/70 px-2.5 py-2'>
            <ListSearch
              query={search}
              label={t('start.deleteHistorySearch')}
              className='h-7 border border-input/70 bg-background/60'
              onChange={setSearch}
            />
          </div>
        )}

        {!hasDeleted ? (
          <div className='flex flex-col items-center justify-center px-5 py-8 text-center'>
            <span className='grid size-9 place-items-center rounded-xl bg-muted text-muted-foreground'>
              <History className='size-4' />
            </span>
            <p className='mt-2.5 text-[11px] font-medium'>{t('start.deleteHistoryEmpty')}</p>
            <p className='mt-1 max-w-[30ch] text-[10px] leading-4 text-muted-foreground'>
              {t('start.deleteHistoryEmptyDescription')}
            </p>
          </div>
        ) : filtered.length === 0 ? (
          <div className='px-4 py-6 text-center text-[11px] text-muted-foreground' role='status'>
            {t('start.deleteHistoryNoResults')}
          </div>
        ) : (
          <ScrollArea className='max-h-72' viewportClassName='max-h-72 p-1.5'>
            <ul aria-label={t('start.deleteHistory')} className='space-y-0.5'>
              {filtered.map((item) => {
                const deletedTime = formatRelativeTime(
                  item.deletedAtMs,
                  locale,
                  t as never,
                  'start.deletedJustNow',
                  'start.deletedAt',
                )
                const pagesText =
                  item.pages > 0
                    ? item.completedPages > 0 && item.completedPages < item.pages
                      ? t('start.deletedPagesProgress', {
                          done: item.completedPages,
                          total: item.pages,
                        })
                      : t('start.deletedPages', { count: item.pages })
                    : null
                const sizeText = item.sizeBytes > 0 ? formatBytes(item.sizeBytes) : null
                const subtitle = [deletedTime, pagesText, sizeText].filter(Boolean).join(' · ')
                const exactTime =
                  Number.isFinite(item.deletedAtMs) && item.deletedAtMs > 0
                    ? new Date(item.deletedAtMs).toLocaleString(locale)
                    : undefined
                const checked = selectedSet.has(item.id)

                return (
                  <li
                    key={item.id}
                    className='flex min-w-0 items-center gap-2 rounded-lg px-2 py-1.5 hover:bg-foreground/[0.045]'
                  >
                    {showSelection && (
                      <Checkbox
                        aria-label={t('start.deleteHistorySelectItem', { name: item.name })}
                        checked={checked}
                        disabled={busy}
                        className='size-3.5 after:inset-0'
                        onCheckedChange={(next) => toggleItem(item.id, Boolean(next))}
                      />
                    )}
                    <div className='min-w-0 flex-1'>
                      <p className='truncate text-[11px] font-medium' title={item.name}>
                        {item.name}
                      </p>
                      {subtitle && (
                        <p
                          className='mt-0.5 truncate text-[9px] text-muted-foreground tabular-nums'
                          title={exactTime}
                        >
                          {subtitle}
                        </p>
                      )}
                    </div>
                    <div className='relative z-10 flex shrink-0 items-center gap-1'>
                      <Button
                        type='button'
                        variant='outline'
                        size='xs'
                        className='h-6 gap-1 px-2 text-[10px]'
                        aria-label={t('start.restoreLabel', { name: item.name })}
                        disabled={busy}
                        onClick={() => {
                          setConfirmingClear(false)
                          onRestoreOne(item.id)
                        }}
                      >
                        <Undo2 className='size-3' />
                        {t('start.restoreAction')}
                      </Button>
                      <Tooltip>
                        <TooltipTrigger
                          render={
                            <Button
                              type='button'
                              variant='ghost'
                              size='icon-xs'
                              className='size-6 text-muted-foreground hover:bg-destructive/10 hover:text-destructive'
                              aria-label={t('start.deletePermanentlyLabel', { name: item.name })}
                              disabled={busy}
                              onClick={() => {
                                setConfirmingClear(false)
                                onPurgeOne(item.id)
                              }}
                            />
                          }
                        >
                          <Trash2 className='size-3' />
                        </TooltipTrigger>
                        <TooltipContent side='top'>{t('start.deletePermanently')}</TooltipContent>
                      </Tooltip>
                    </div>
                  </li>
                )
              })}
            </ul>
          </ScrollArea>
        )}

        {hasDeleted && (confirmingClear || activeSelectedIds.length > 0 || showSelection) && (
          <footer className='flex items-center justify-between gap-2 border-t border-border/70 bg-muted/25 px-3 py-2'>
            {confirmingClear ? (
              <>
                <span className='min-w-0 truncate text-[10px] font-medium text-destructive'>
                  {t('start.clearDeleteHistoryConfirm', { count: deletedProjects.length })}
                </span>
                <div className='flex shrink-0 items-center gap-1.5'>
                  <Button
                    type='button'
                    variant='ghost'
                    size='xs'
                    className='h-6 px-2 text-[10px]'
                    disabled={busy}
                    onClick={() => setConfirmingClear(false)}
                  >
                    {t('common.cancel')}
                  </Button>
                  <Button
                    type='button'
                    variant='destructive'
                    size='xs'
                    className='h-6 px-2 text-[10px]'
                    disabled={busy}
                    onClick={() => {
                      setConfirmingClear(false)
                      setSelectedIds([])
                      onPurgeAll()
                    }}
                  >
                    {t('start.clearDeleteHistoryAction')}
                  </Button>
                </div>
              </>
            ) : activeSelectedIds.length > 0 ? (
              <>
                <label className='flex cursor-pointer items-center gap-1.5 text-[10px] text-muted-foreground select-none'>
                  <Checkbox
                    checked={allFilteredSelected}
                    disabled={busy}
                    className='size-3.5 after:inset-0'
                    onCheckedChange={(next) => toggleAllFiltered(Boolean(next))}
                  />
                  <span className='tabular-nums'>
                    {t('start.deleteHistorySelected', { count: activeSelectedIds.length })}
                  </span>
                </label>
                <div className='flex shrink-0 items-center gap-1.5'>
                  <Button
                    type='button'
                    variant='ghost'
                    size='xs'
                    className='h-6 px-2 text-[10px] text-destructive hover:bg-destructive/10 hover:text-destructive'
                    disabled={busy}
                    onClick={() => {
                      const ids = [...activeSelectedIds]
                      setSelectedIds([])
                      onPurgeMany(ids)
                    }}
                  >
                    {t('start.deleteSelectedPermanently', { count: activeSelectedIds.length })}
                  </Button>
                  <Button
                    type='button'
                    size='xs'
                    className='h-6 gap-1 px-2 text-[10px]'
                    disabled={busy}
                    onClick={() => {
                      const ids = [...activeSelectedIds]
                      setSelectedIds([])
                      onRestoreMany(ids)
                    }}
                  >
                    <Undo2 className='size-3' />
                    {t('start.restoreSelected', { count: activeSelectedIds.length })}
                  </Button>
                </div>
              </>
            ) : (
              <>
                <label className='flex cursor-pointer items-center gap-1.5 text-[10px] text-muted-foreground select-none'>
                  <Checkbox
                    checked={allFilteredSelected}
                    disabled={busy}
                    className='size-3.5 after:inset-0'
                    onCheckedChange={(next) => toggleAllFiltered(Boolean(next))}
                  />
                  <span>{t('start.deleteHistorySelectAll')}</span>
                </label>
                <Button
                  type='button'
                  variant='outline'
                  size='xs'
                  className='h-6 gap-1 px-2 text-[10px]'
                  disabled={busy}
                  onClick={() => onRestoreMany(filtered.map((item) => item.id))}
                >
                  <Undo2 className='size-3' />
                  {t('start.restoreAll')}
                </Button>
              </>
            )}
          </footer>
        )}
      </PopoverContent>
    </Popover>
  )
}
