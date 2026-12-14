'use client'

import { useMutation } from '@tanstack/react-query'
import { useVirtualizer } from '@tanstack/react-virtual'
import {
  AppWindow,
  ArrowUpDown,
  Copy,
  ExternalLink,
  Folder,
  FolderOpen,
  FolderPlus,
  Library,
  MoreHorizontal,
  Pencil,
  Plus,
  Settings,
  Trash2,
  Upload,
} from 'lucide-react'
import { useMemo, useRef, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'

import { DropOverlay, useFileDrop } from '@/components/controls/DropOverlay'
import { ListSearch } from '@/components/controls/PickerSearch'
import { Gallery } from '@/components/start/Gallery'
import { pageKey, projectKey, projectsKey, refresh, send, useProjects } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { commands } from '@koharu/ipc/protocol'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogMedia,
  AlertDialogTitle,
} from '@koharu/ui/components/alert-dialog'
import { Button } from '@koharu/ui/components/button'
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
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@koharu/ui/components/dropdown-menu'
import { Input } from '@koharu/ui/components/input'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { ToggleGroup, ToggleGroupItem } from '@koharu/ui/components/toggle-group'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'

const emptyProjects: string[] = []

export function StartView() {
  const { t } = useTranslation()
  const setSettingsOpen = useKoharuStore((state) => state.setSettingsOpen)
  const galleryOpen = useKoharuStore((state) => state.galleryOpen)
  const setGalleryOpen = useKoharuStore((state) => state.setGalleryOpen)
  const setReading = useKoharuStore((state) => state.setReading)
  const list = useProjects()
  const projects = list.data ?? emptyProjects
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState<'recent' | 'name-asc' | 'name-desc'>('recent')
  const filter = useComboboxFilter()
  const matches = useMemo(() => {
    const filtered = projects.filter((project) => filter.contains(project, query))
    if (sort === 'recent') return filtered
    return [...filtered].sort((a, b) =>
      sort === 'name-asc'
        ? a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' })
        : b.localeCompare(a, undefined, { numeric: true, sensitivity: 'base' }),
    )
  }, [filter, projects, query, sort])
  const [name, setName] = useState('')
  const [projectToDelete, setProjectToDelete] = useState<string | null>(null)
  const [projectToRename, setProjectToRename] = useState<string | null>(null)
  const [renameValue, setRenameValue] = useState('')
  const dropping = useMutation({
    mutationFn: (paths: string[]) => commands.openPaths(paths),
    onMutate: () => setReading(false),
    onSuccess: () => refresh(projectsKey, projectKey, pageKey),
  })
  const { dragging, count: dropCount } = useFileDrop((paths) => {
    if (!dropping.isPending) dropping.mutate(paths)
  }, !galleryOpen)
  const creation = useMutation({
    mutationFn: (projectName: string) => commands.create(projectName),
    onMutate: () => setReading(false),
    onSuccess: async () => {
      await refresh(projectKey, pageKey)
      setName('')
    },
  })
  const opening = useMutation({
    mutationFn: (projectName: string) => commands.open(projectName),
    onMutate: () => setReading(false),
    onSuccess: () => refresh(projectKey, pageKey),
  })
  const openingInNewWindow = useMutation({
    mutationFn: (projectName: string) => commands.newWindow(projectName),
  })
  const deletion = useMutation({
    mutationFn: (projectName: string) => commands.deleteProject(projectName),
    onSuccess: async () => {
      await refresh(projectsKey)
      setProjectToDelete(null)
    },
  })
  const renaming = useMutation({
    mutationFn: ({ from, to }: { from: string; to: string }) => commands.renameProject(from, to),
    onSuccess: async () => {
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
    list.isFetching ||
    creation.isPending ||
    opening.isPending ||
    openingInNewWindow.isPending ||
    deletion.isPending ||
    renaming.isPending ||
    duplicating.isPending ||
    dropping.isPending

  const createProject = (event: FormEvent) => {
    event.preventDefault()
    const projectName = name.trim()
    if (projectName && !busy) creation.mutate(projectName)
  }

  return (
    <>
      {/* The page scrolls only in a window too short for the panel, which otherwise fills the
          window, its list scrolling inside it. */}
      <main className='relative min-h-0 flex-1 overflow-y-auto bg-[var(--surface-canvas)]'>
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
                value={[galleryOpen ? 'gallery' : 'projects']}
                onValueChange={([next]) => next && setGalleryOpen(next === 'gallery')}
                aria-label={t('start.views')}
                className='rounded-lg border border-input bg-background p-0.5'
              >
                <ToggleGroupItem
                  value='projects'
                  className='h-7 gap-1.5 px-2.5 text-[10px] text-muted-foreground aria-pressed:bg-primary aria-pressed:text-primary-foreground hover:aria-pressed:bg-primary/90'
                >
                  <Folder className='size-3' /> {t('start.projectList')}
                </ToggleGroupItem>
                <ToggleGroupItem
                  value='gallery'
                  className='h-7 gap-1.5 px-2.5 text-[10px] text-muted-foreground aria-pressed:bg-primary aria-pressed:text-primary-foreground hover:aria-pressed:bg-primary/90'
                >
                  <Library className='size-3' /> {t('gallery.title')}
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
          {galleryOpen && <Gallery />}
          <div
            hidden={galleryOpen}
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
              </form>

              <div className='mt-auto space-y-2 pt-8'>
                <div className='flex items-center gap-2 rounded-xl border border-dashed border-border/80 bg-background/40 px-3 py-2 text-[10px] text-muted-foreground'>
                  <Upload className='size-3.5 shrink-0 text-primary/80' />
                  <span>{t('drop.startHint')}</span>
                </div>
                <p className='text-[10px] leading-4 text-muted-foreground'>
                  {t('start.storageHint')}
                </p>
              </div>
            </aside>

            <section
              className='flex min-h-[320px] min-w-0 flex-col'
              aria-labelledby='project-list-title'
            >
              <header className='flex h-14 shrink-0 items-center border-b border-border/70 px-5'>
                <h2 id='project-list-title' className='text-[12px] font-semibold'>
                  {t('start.yourProjects')}
                </h2>
                <span className='ml-2 rounded-full bg-muted px-2 py-0.5 text-[9px] text-muted-foreground tabular-nums'>
                  {projects.length}
                </span>
                <div className='ml-auto flex items-center gap-1.5'>
                  {projects.length > 0 && (
                    <>
                      <ListSearch
                        query={query}
                        label={t('start.search')}
                        className='w-44'
                        onChange={setQuery}
                      />
                      <DropdownMenu>
                        <Tooltip>
                          <TooltipTrigger
                            render={
                              <DropdownMenuTrigger
                                render={
                                  <Button
                                    type='button'
                                    variant='ghost'
                                    size='icon-sm'
                                    className='size-7 shrink-0 text-muted-foreground hover:bg-foreground/[0.05] hover:text-foreground'
                                    aria-label={t('start.sort.label')}
                                  />
                                }
                              >
                                <ArrowUpDown className='size-3.5' />
                              </DropdownMenuTrigger>
                            }
                          />
                          <TooltipContent side='bottom'>{t('start.sort.label')}</TooltipContent>
                        </Tooltip>
                        <DropdownMenuContent align='end' className='w-36'>
                          {(['recent', 'name-asc', 'name-desc'] as const).map((option) => (
                            <DropdownMenuItem
                              key={option}
                              className={sort === option ? 'font-medium text-primary' : undefined}
                              onClick={() => setSort(option)}
                            >
                              {t(`start.sort.${option}`)}
                            </DropdownMenuItem>
                          ))}
                        </DropdownMenuContent>
                      </DropdownMenu>
                    </>
                  )}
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
              </header>

              {/* Outside the scroll area, whose content takes only its children's
                  height, so these fill the space under the header; a bottom padding
                  as tall as the header centres them on the whole panel. */}
              {list.isFetching && projects.length === 0 ? (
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
                <p
                  className='grid flex-1 place-items-center px-6 pb-14 text-center text-[11px] text-muted-foreground'
                  role='status'
                >
                  {t('start.noResults')}
                </p>
              ) : (
                // Anew for each query, so a filtered list starts at its top.
                <ProjectList
                  key={query}
                  projects={matches}
                  fetching={list.isFetching}
                  busy={busy}
                  onOpen={(project) => !busy && opening.mutate(project)}
                  onOpenInNewWindow={(project) => !busy && openingInNewWindow.mutate(project)}
                  onRename={beginRename}
                  onDuplicate={(project) => !busy && duplicating.mutate(project)}
                  onReveal={(project) => reveal(project)}
                  onDelete={setProjectToDelete}
                />
              )}
            </section>
          </div>
        </section>
      </main>

      <AlertDialog
        open={projectToDelete !== null}
        onOpenChange={(open) => {
          if (!open && !busy) setProjectToDelete(null)
        }}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogMedia className='bg-destructive/10 text-destructive'>
              <Trash2 className='size-5' />
            </AlertDialogMedia>
            <AlertDialogTitle>{t('start.deleteTitle')}</AlertDialogTitle>
            <AlertDialogDescription>
              {t('start.deleteDescription', { name: projectToDelete })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel disabled={busy}>{t('common.cancel')}</AlertDialogCancel>
            <AlertDialogAction
              variant='destructive'
              disabled={busy}
              aria-busy={busy}
              onClick={() => projectToDelete && !busy && deletion.mutate(projectToDelete)}
            >
              {busy ? t('start.deleting') : t('start.deleteAction')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>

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

const rowHeight = 52

/** The projects, each opening on a click. Only the rows in view exist, as a library can hold
 * thousands of projects. */
function ProjectList({
  projects,
  fetching,
  busy,
  onOpen,
  onOpenInNewWindow,
  onRename,
  onDuplicate,
  onReveal,
  onDelete,
}: {
  projects: string[]
  fetching: boolean
  busy: boolean
  onOpen: (project: string) => void
  onOpenInNewWindow: (project: string) => void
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
    getItemKey: (index) => projects[index] ?? index,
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
          return (
            <li
              key={row.key}
              aria-setsize={projects.length}
              aria-posinset={row.index + 1}
              className='group absolute inset-x-0 top-0 flex h-13 min-w-0 items-center rounded-lg hover:bg-foreground/[0.045]'
              style={{ transform: `translateY(${row.start}px)` }}
            >
              <ContextMenu>
                <ContextMenuTrigger className='flex h-full min-w-0 flex-1 items-center'>
                  <button
                    type='button'
                    className='flex h-full min-w-0 flex-1 items-center gap-3 rounded-lg px-3 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset'
                    onClick={() => onOpen(project)}
                    disabled={busy}
                  >
                    <span className='grid size-8 shrink-0 place-items-center rounded-lg bg-accent text-accent-foreground'>
                      <Folder className='size-4' />
                    </span>
                    <span className='min-w-0'>
                      <span className='block truncate text-[11px] font-medium'>{project}</span>
                      <span className='mt-0.5 block text-[9px] text-muted-foreground'>
                        {t('start.projectKind')}
                      </span>
                    </span>
                  </button>
                </ContextMenuTrigger>
                <ContextMenuContent className='w-auto min-w-36'>
                  <ProjectActions
                    Item={ContextMenuItem}
                    Separator={ContextMenuSeparator}
                    onOpenInNewWindow={() => onOpenInNewWindow(project)}
                    onRename={() => onRename(project)}
                    onDuplicate={() => onDuplicate(project)}
                    onReveal={() => onReveal(project)}
                    onDelete={() => onDelete(project)}
                  />
                </ContextMenuContent>
              </ContextMenu>
              <DropdownMenu>
                <DropdownMenuTrigger
                  render={
                    <Button
                      type='button'
                      size='icon-sm'
                      variant='ghost'
                      className='size-7 shrink-0 text-muted-foreground opacity-0 group-hover:opacity-100 hover:text-foreground focus-visible:opacity-100 aria-expanded:opacity-100'
                      aria-label={t('navigator.actionsFor', { page: project })}
                      disabled={busy}
                    />
                  }
                >
                  <MoreHorizontal strokeWidth={1.5} className='size-3.5' />
                </DropdownMenuTrigger>
                <DropdownMenuContent align='end' className='w-auto min-w-36'>
                  <ProjectActions
                    Item={DropdownMenuItem}
                    Separator={DropdownMenuSeparator}
                    onOpenInNewWindow={() => onOpenInNewWindow(project)}
                    onRename={() => onRename(project)}
                    onDuplicate={() => onDuplicate(project)}
                    onReveal={() => onReveal(project)}
                    onDelete={() => onDelete(project)}
                  />
                </DropdownMenuContent>
              </DropdownMenu>
              <Button
                type='button'
                size='icon-sm'
                variant='ghost'
                className='mr-2 size-7 shrink-0 text-muted-foreground opacity-0 group-hover:opacity-100 hover:text-foreground focus-visible:opacity-100'
                aria-label={t('start.deleteLabel', { name: project })}
                onClick={() => onDelete(project)}
                disabled={busy}
              >
                <Trash2 strokeWidth={1.5} className='size-3.5' />
              </Button>
            </li>
          )
        })}
      </ul>
    </ScrollArea>
  )
}

function ProjectActions({
  Item,
  Separator,
  onOpenInNewWindow,
  onRename,
  onDuplicate,
  onReveal,
  onDelete,
}: {
  Item: typeof DropdownMenuItem | typeof ContextMenuItem
  Separator: typeof DropdownMenuSeparator | typeof ContextMenuSeparator
  onOpenInNewWindow: () => void
  onRename: () => void
  onDuplicate: () => void
  onReveal: () => void
  onDelete: () => void
}) {
  const { t } = useTranslation()
  return (
    <>
      <Item onClick={onOpenInNewWindow}>
        <AppWindow className='size-3.5' />
        {t('start.openInNewWindow')}
      </Item>
      <Separator />
      <Item onClick={onRename}>
        <Pencil className='size-3.5' />
        {t('start.renameAction')}
      </Item>
      <Item onClick={onDuplicate}>
        <Copy className='size-3.5' />
        {t('start.duplicateAction')}
      </Item>
      <Item onClick={onReveal}>
        <ExternalLink className='size-3.5' />
        {t('start.revealAction')}
      </Item>
      <Separator />
      <Item variant='destructive' onClick={onDelete}>
        <Trash2 className='size-3.5' />
        {t('start.deleteAction')}
      </Item>
    </>
  )
}
