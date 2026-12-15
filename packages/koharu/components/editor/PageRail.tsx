'use client'

import {
  DndContext,
  PointerSensor,
  pointerWithin,
  useDraggable,
  useDroppable,
  useSensor,
  useSensors,
} from '@dnd-kit/core'
import { useMutation, useQuery } from '@tanstack/react-query'
import { observeElementRect, useVirtualizer } from '@tanstack/react-virtual'
import {
  Check,
  FilePlus2,
  FolderOpen,
  ListFilter,
  LoaderCircle,
  MoreHorizontal,
  Search,
  Settings,
  X,
} from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useDebounce } from 'use-debounce'

import { HardwareStatus } from '@/components/editor/HardwareStatus'
import { ResourceMonitor } from '@/components/editor/ResourceMonitor'
import { send, thumbnailKey, useImportPages, usePage, useProject } from '@/lib/queries'
import { deletePages, movePage } from '@/lib/scene'
import { pipelineStages, useKoharuStore } from '@/lib/store'
import { commands, type ImportSource, type PageSummary, type Stage } from '@koharu/ipc/protocol'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@koharu/ui/components/alert-dialog'
import { Button } from '@koharu/ui/components/button'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger,
} from '@koharu/ui/components/context-menu'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@koharu/ui/components/dropdown-menu'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'
import { cn } from '@koharu/ui/lib/utils'

const emptyPages: PageSummary[] = []

type PageStatusFilter = 'all' | 'untranslated' | 'partial' | 'translated' | 'failed' | 'noText'
type PageSortBy = 'order' | 'untranslated' | 'mostTexts' | 'fewestTexts'

const PAGE_FILTERS: readonly PageStatusFilter[] = [
  'all',
  'untranslated',
  'partial',
  'translated',
  'failed',
  'noText',
]

const PAGE_SORTS: readonly PageSortBy[] = ['order', 'untranslated', 'mostTexts', 'fewestTexts']

export function PageRail() {
  const { t } = useTranslation()
  const project = useProject().data
  const pages = project?.pages ?? emptyPages
  const active = usePage().data?.id ?? null
  const selected = useKoharuStore((state) => state.selectedPages)
  const selectPages = useKoharuStore((state) => state.selectPages)
  const selectLayers = useKoharuStore((state) => state.selectLayers)
  const setSettingsOpen = useKoharuStore((state) => state.setSettingsOpen)
  const failedJobPagesKey = useKoharuStore((state) => {
    const ids: string[] = []
    for (const job of Object.values(state.jobs)) {
      if (job.state === 'failed') ids.push(...job.failed)
    }
    return ids.join('\0')
  })
  const { importPages, importing } = useImportPages()
  const anchor = useRef<number | null>(null)
  // A page being dragged, and the place of the page it's over.
  const [dragged, setDragged] = useState<{ page: string; target: number | null } | null>(null)
  const sensors = useSensors(useSensor(PointerSensor, { activationConstraint: { distance: 4 } }))
  // The page(s) Delete asks about, kept while its dialog closes so the dialog still names them.
  const [pagesToDelete, setPagesToDelete] = useState<{ pages: string[]; number: number } | null>(
    null,
  )
  const [confirmingDelete, setConfirmingDelete] = useState(false)
  const [query, setQuery] = useState('')
  const [statusFilter, setStatusFilter] = useState<PageStatusFilter>('all')
  const [sortBy, setSortBy] = useState<PageSortBy>('order')

  const failedIds = useMemo(() => {
    if (!failedJobPagesKey) return []
    const pageSet = new Set(pages.map((page) => page.id))
    return [...new Set(failedJobPagesKey.split('\0'))].filter((id) => pageSet.has(id))
  }, [failedJobPagesKey, pages])
  const failedSet = useMemo(() => new Set(failedIds), [failedIds])

  const visibleEntries = useMemo(() => {
    const trimmed = query.trim().toLowerCase()
    const filtered = pages
      .map((page, originalIndex) => ({ page, originalIndex }))
      .filter(({ page, originalIndex }) => {
        switch (statusFilter) {
          case 'untranslated':
            if (!(page.texts === 0 || page.translated < page.texts)) return false
            break
          case 'partial':
            if (!(page.texts > 0 && page.translated > 0 && page.translated < page.texts))
              return false
            break
          case 'translated':
            if (!(page.texts > 0 && page.translated >= page.texts)) return false
            break
          case 'failed':
            if (!failedSet.has(page.id)) return false
            break
          case 'noText':
            if (page.texts !== 0) return false
            break
          default:
            break
        }
        if (!trimmed) return true
        const pageNum = String(originalIndex + 1)
        const label = t('navigator.pageNumber', { number: originalIndex + 1 }).toLowerCase()
        const dims = `${page.size.width}x${page.size.height} ${page.size.width} × ${page.size.height}`
        return (
          pageNum.includes(trimmed) ||
          label.includes(trimmed) ||
          dims.includes(trimmed) ||
          (trimmed === 'failed' && failedSet.has(page.id))
        )
      })

    if (sortBy === 'order') return filtered
    return [...filtered].sort((a, b) => {
      if (sortBy === 'untranslated') {
        const remA = a.page.texts === 0 ? 1 : Math.max(0, a.page.texts - a.page.translated)
        const remB = b.page.texts === 0 ? 1 : Math.max(0, b.page.texts - b.page.translated)
        if (remB !== remA) return remB - remA
      } else if (sortBy === 'mostTexts') {
        if (b.page.texts !== a.page.texts) return b.page.texts - a.page.texts
      } else if (sortBy === 'fewestTexts') {
        if (a.page.texts !== b.page.texts) return a.page.texts - b.page.texts
      }
      return a.originalIndex - b.originalIndex
    })
  }, [pages, query, statusFilter, sortBy, failedSet, t])

  const isFiltered = query.trim().length > 0 || statusFilter !== 'all'
  const hasFilterOrSort = statusFilter !== 'all' || sortBy !== 'order'
  const isCustomOrder = isFiltered || sortBy !== 'order'

  const pageList = useRef<HTMLDivElement>(null)
  const pageVirtualizer = useVirtualizer({
    count: visibleEntries.length,
    getScrollElement: () => pageList.current,
    getItemKey: (index) => visibleEntries[index]?.page.id ?? index,
    estimateSize: () => 72,
    gap: 2,
    overscan: 6,
    initialRect: { width: 240, height: 600 },
    observeElementRect: (instance, callback) =>
      observeElementRect(instance, (rect) =>
        callback({ width: rect.width || 240, height: rect.height || 600 }),
      ),
  })

  const activeVisibleIndex = visibleEntries.findIndex((entry) => entry.page.id === active)
  useEffect(() => {
    if (activeVisibleIndex >= 0) {
      pageVirtualizer.scrollToIndex(activeVisibleIndex, { align: 'auto' })
    }
  }, [activeVisibleIndex, pageVirtualizer])

  const untranslatedIds = pages
    .filter((page) => page.texts === 0 || page.translated < page.texts)
    .map((page) => page.id)

  const targetPagesFor = (pageId: string) =>
    selected.length > 1 && selected.includes(pageId)
      ? pages.map((item) => item.id).filter((id) => selected.includes(id))
      : [pageId]

  const select = (visibleIndex: number, additive: boolean, range: boolean) => {
    const entry = visibleEntries[visibleIndex]
    if (!entry) return
    const { page } = entry
    let next: string[]
    if (range && anchor.current !== null) {
      const start = Math.min(anchor.current, visibleIndex)
      const end = Math.max(anchor.current, visibleIndex)
      const rangeIds = visibleEntries.slice(start, end + 1).map((item) => item.page.id)
      next = additive ? [...new Set([...selected, ...rangeIds])] : rangeIds
    } else if (additive) {
      next = selected.includes(page.id)
        ? selected.filter((id) => id !== page.id)
        : [...selected, page.id]
      anchor.current = visibleIndex
    } else {
      next = [page.id]
      anchor.current = visibleIndex
    }
    selectPages(next)
    if (page.id !== active) {
      selectLayers([])
      send(commands.show, page.id, null)
    }
  }

  const deletion = useMutation({
    mutationFn: (ids: string[]) => deletePages(ids),
    onSuccess: (_, ids) => {
      selectPages(selected.filter((selectedPage) => !ids.includes(selectedPage)))
      if (active && ids.includes(active)) selectLayers([])
    },
  })

  /** A page dropped on another takes its place; `move_page` counts its index after the page is
   * taken out, which is that place either way. */
  const drop = (target: number | null) => {
    const page = dragged?.page
    setDragged(null)
    if (page !== undefined && target !== null && pages[target]?.id !== page) {
      send(movePage, page, target)
    }
  }

  return (
    <>
      <aside className='flex h-full min-h-0 flex-col bg-[var(--surface-sidebar)]'>
        <header className='flex h-10 shrink-0 items-center px-2.5'>
          <div className='flex min-w-0 items-center gap-2'>
            <h2 className='text-[11px] font-semibold'>{t('navigator.pages')}</h2>
            <span className='rounded-full bg-primary/[0.07] px-1.5 py-0.5 text-[9px] text-muted-foreground tabular-nums'>
              {isFiltered ? `${visibleEntries.length} / ${pages.length}` : pages.length}
            </span>
          </div>
          {/* One selected page behaves exactly like acting on the active
              page, so saying so would be noise. */}
          {selected.length > 1 && (
            <span
              role='status'
              aria-live='polite'
              className='ml-auto text-[9px] text-muted-foreground tabular-nums'
            >
              {t('navigator.selected', { count: selected.length })}
            </span>
          )}
          {pages.length > 0 && (
            <DropdownMenu>
              <DropdownMenuTrigger
                render={
                  <Button
                    type='button'
                    variant='ghost'
                    size='icon-xs'
                    aria-label={t('navigator.selectMenu')}
                    className={cn(
                      'size-6 shrink-0 text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground',
                      selected.length <= 1 ? 'ml-auto' : 'ml-1',
                    )}
                  />
                }
              >
                <MoreHorizontal className='size-3.5' />
              </DropdownMenuTrigger>
              <DropdownMenuContent align='end' className={pageMenu}>
                <DropdownMenuItem
                  className={pageMenuItem}
                  onClick={() => selectPages(visibleEntries.map((entry) => entry.page.id))}
                >
                  {t('navigator.selectAll')}
                </DropdownMenuItem>
                <DropdownMenuItem
                  className={pageMenuItem}
                  disabled={untranslatedIds.length === 0}
                  onClick={() => selectPages(untranslatedIds)}
                >
                  {t('navigator.selectUntranslated', { count: untranslatedIds.length })}
                </DropdownMenuItem>
                <DropdownMenuItem
                  className={pageMenuItem}
                  disabled={failedIds.length === 0}
                  onClick={() => selectPages(failedIds)}
                >
                  {t('navigator.selectFailed', { count: failedIds.length })}
                </DropdownMenuItem>
                {selected.length > 1 && active && (
                  <>
                    <DropdownMenuSeparator />
                    <DropdownMenuItem
                      className={pageMenuItem}
                      onClick={() => selectPages([active])}
                    >
                      {t('navigator.clearSelection')}
                    </DropdownMenuItem>
                  </>
                )}
              </DropdownMenuContent>
            </DropdownMenu>
          )}
        </header>

        {pages.length > 0 && (
          <div className='flex shrink-0 items-center gap-1 px-2 pb-1.5'>
            <div className='relative flex min-w-0 flex-1 items-center'>
              <Search
                className='pointer-events-none absolute left-2 size-3 text-muted-foreground'
                aria-hidden='true'
              />
              <input
                type='text'
                value={query}
                onChange={(event) => {
                  setQuery(event.target.value)
                  anchor.current = null
                }}
                placeholder={t('navigator.filterPages')}
                aria-label={t('navigator.filterPages')}
                className='h-7 w-full rounded-lg border border-border/50 bg-[var(--surface-well)] pr-6 pl-6.5 text-[11px] text-foreground placeholder:text-muted-foreground focus:border-ring focus:outline-none'
              />
              {query && (
                <button
                  type='button'
                  aria-label={t('navigator.clearFilter')}
                  onClick={() => {
                    setQuery('')
                    anchor.current = null
                  }}
                  className='absolute right-1.5 flex size-4 items-center justify-center rounded text-muted-foreground hover:text-foreground'
                >
                  <X className='size-3' />
                </button>
              )}
            </div>
            <Popover>
              <PopoverTrigger
                render={
                  <Button
                    type='button'
                    variant='ghost'
                    size='icon-xs'
                    aria-label={t('navigator.filterAndSort')}
                    className={cn(
                      'size-7 shrink-0 rounded-lg border border-border/50 bg-[var(--surface-well)] text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground',
                      hasFilterOrSort && 'border-primary/40 bg-primary/10 text-primary',
                    )}
                  />
                }
              >
                <ListFilter className='size-3.5' />
              </PopoverTrigger>
              <PopoverContent
                align='end'
                sideOffset={4}
                className='w-52 gap-0 overflow-hidden rounded-xl border border-border/60 bg-[var(--surface-floating)] p-2 shadow-[var(--shadow-panel)]'
              >
                <div className='space-y-2.5 text-[11px]'>
                  <div>
                    <div className='mb-1 flex items-center justify-between'>
                      <span className='text-[10px] font-medium text-muted-foreground'>
                        {t('navigator.filterByStatus')}
                      </span>
                      {hasFilterOrSort && (
                        <button
                          type='button'
                          onClick={() => {
                            setStatusFilter('all')
                            setSortBy('order')
                            anchor.current = null
                          }}
                          className='text-[10px] text-primary hover:underline'
                        >
                          {t('navigator.resetFilters')}
                        </button>
                      )}
                    </div>
                    <div className='grid grid-cols-2 gap-1'>
                      {PAGE_FILTERS.map((filter) => {
                        const activeFilter = statusFilter === filter
                        return (
                          <button
                            key={filter}
                            type='button'
                            onClick={() => {
                              setStatusFilter(filter)
                              anchor.current = null
                            }}
                            className={cn(
                              'flex items-center justify-between rounded-md px-2 py-1 text-left text-[10px] transition-colors',
                              activeFilter
                                ? 'bg-primary/15 font-medium text-primary'
                                : 'text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground',
                            )}
                          >
                            <span className='truncate'>{t(`navigator.filter.${filter}`)}</span>
                            {filter === 'failed' && failedIds.length > 0 && (
                              <span className='ml-1 text-[9px] tabular-nums'>
                                {failedIds.length}
                              </span>
                            )}
                          </button>
                        )
                      })}
                    </div>
                  </div>
                  <div className='border-t border-border/50 pt-2'>
                    <span className='mb-1 block text-[10px] font-medium text-muted-foreground'>
                      {t('navigator.sortBy')}
                    </span>
                    <div className='space-y-0.5'>
                      {PAGE_SORTS.map((sort) => (
                        <button
                          key={sort}
                          type='button'
                          onClick={() => {
                            setSortBy(sort)
                            anchor.current = null
                          }}
                          className={cn(
                            'flex w-full items-center justify-between rounded-md px-2 py-1 text-left text-[10px] transition-colors',
                            sortBy === sort
                              ? 'bg-primary/15 font-medium text-primary'
                              : 'text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground',
                          )}
                        >
                          <span>{t(`navigator.sort.${sort}`)}</span>
                          {sortBy === sort && <Check className='size-3 shrink-0' />}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </PopoverContent>
            </Popover>
          </div>
        )}

        {pages.length === 0 ? (
          <div className='flex min-h-0 flex-1 flex-col items-center justify-center px-4 text-center'>
            <p className='text-[11px] font-medium'>{t('navigator.emptyTitle')}</p>
            <p className='mt-1 text-[10px] leading-4 text-muted-foreground'>
              {t('navigator.emptyDescription')}
            </p>
            <div className='mt-3'>
              <PageImportMenu importing={importing} onImport={importPages} />
            </div>
          </div>
        ) : visibleEntries.length === 0 ? (
          <div className='flex min-h-0 flex-1 flex-col items-center justify-center px-4 text-center'>
            <p className='text-[11px] font-medium text-muted-foreground'>
              {t('navigator.noMatchingPages')}
            </p>
            <Button
              type='button'
              size='xs'
              variant='outline'
              className='mt-2 text-[10px]'
              onClick={() => {
                setQuery('')
                setStatusFilter('all')
                setSortBy('order')
                anchor.current = null
              }}
            >
              {t('navigator.resetFilters')}
            </Button>
          </div>
        ) : (
          <DndContext
            sensors={sensors}
            collisionDetection={pointerWithin}
            onDragStart={({ active }) => {
              if (!isCustomOrder) setDragged({ page: String(active.id), target: null })
            }}
            onDragOver={({ over }) =>
              setDragged(
                (current) =>
                  current && {
                    ...current,
                    target: over ? pages.findIndex((page) => page.id === over.id) : null,
                  },
              )
            }
            onDragCancel={() => setDragged(null)}
            onDragEnd={({ over }) =>
              drop(over ? pages.findIndex((page) => page.id === over.id) : null)
            }
          >
            <ScrollArea
              className='min-h-0 flex-1'
              viewportClassName='px-1.5 py-1.5'
              viewportRef={pageList}
            >
              <div
                className='relative w-full touch-none'
                style={{ height: pageVirtualizer.getTotalSize() }}
              >
                {pageVirtualizer.getVirtualItems().map((virtualRow) => {
                  const entry = visibleEntries[virtualRow.index]
                  if (!entry) return null
                  const { page, originalIndex } = entry
                  return (
                    <div
                      key={virtualRow.key}
                      data-index={virtualRow.index}
                      className='absolute top-0 left-0 w-full'
                      style={{ transform: `translateY(${virtualRow.start}px)` }}
                    >
                      <PageItem
                        page={page}
                        index={originalIndex}
                        revision={project?.revisions[page.id]}
                        active={active === page.id}
                        selected={selected.includes(page.id)}
                        failed={failedSet.has(page.id)}
                        reorderDisabled={isCustomOrder}
                        dragged={dragged?.page === page.id}
                        target={dragged !== null && dragged.target === originalIndex}
                        onSelect={(additive, range) => select(virtualRow.index, additive, range)}
                        actionCount={targetPagesFor(page.id).length}
                        onRun={(stage) =>
                          send(commands.runPipeline, { pages: targetPagesFor(page.id) }, [stage])
                        }
                        onDelete={() => {
                          setPagesToDelete({
                            pages: targetPagesFor(page.id),
                            number: originalIndex + 1,
                          })
                          setConfirmingDelete(true)
                        }}
                      />
                    </div>
                  )
                })}
              </div>
            </ScrollArea>
          </DndContext>
        )}

        <div className='mt-auto flex shrink-0 items-center gap-1.5 border-t border-border/40 px-1.5 py-1.5'>
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type='button'
                  variant='ghost'
                  size='icon'
                  className='size-6 text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground'
                  aria-label={t('menu.settings')}
                  onClick={() => setSettingsOpen(true)}
                />
              }
            >
              <Settings className='size-3.5' />
            </TooltipTrigger>
            <TooltipContent side='right'>{t('menu.settings')}</TooltipContent>
          </Tooltip>
          <HardwareStatus />
          <ResourceMonitor />
        </div>
      </aside>
      <AlertDialog open={confirmingDelete} onOpenChange={setConfirmingDelete}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('navigator.deleteTitle')}</AlertDialogTitle>
            <AlertDialogDescription>
              {pagesToDelete && pagesToDelete.pages.length > 1
                ? t('navigator.deleteManyDescription', { count: pagesToDelete.pages.length })
                : t('navigator.deleteDescription', {
                    page: t('navigator.pageNumber', { number: pagesToDelete?.number }),
                  })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t('common.cancel')}</AlertDialogCancel>
            <AlertDialogAction
              variant='destructive'
              onClick={() => {
                setConfirmingDelete(false)
                if (pagesToDelete !== null) deletion.mutate(pagesToDelete.pages)
              }}
            >
              {t('navigator.delete')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  )
}

function PageImportMenu({
  importing,
  onImport,
}: {
  importing: boolean
  onImport: (source: ImportSource) => void
}) {
  const { t } = useTranslation()
  const icon = importing ? (
    <LoaderCircle className='size-3.5 animate-spin' />
  ) : (
    <FilePlus2 className='size-3.5' />
  )

  return (
    <DropdownMenu>
      <DropdownMenuTrigger
        render={
          <Button
            size='sm'
            variant='outline'
            disabled={importing}
            aria-busy={importing}
            className='rounded-lg text-[10px]'
          />
        }
      >
        {icon}
        {importing ? t('navigator.importingAction') : t('navigator.importAction')}
      </DropdownMenuTrigger>
      <DropdownMenuContent align='start' className='w-auto min-w-20'>
        <DropdownMenuItem disabled={importing} onClick={() => onImport('files')}>
          <FilePlus2 />
          {t('navigator.importFiles')}
        </DropdownMenuItem>
        <DropdownMenuItem disabled={importing} onClick={() => onImport('folder')}>
          <FolderOpen />
          {t('navigator.importFolder')}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

function PageItem({
  page,
  index,
  revision,
  active,
  selected,
  failed,
  reorderDisabled,
  actionCount,
  dragged,
  target,
  onSelect,
  onRun,
  onDelete,
}: {
  page: PageSummary
  index: number
  /** The project's revision when a change last named this page, so its thumbnail follows its
   * edits. */
  revision: string | undefined
  active: boolean
  selected: boolean
  failed: boolean
  reorderDisabled: boolean
  actionCount: number
  dragged: boolean
  target: boolean
  onSelect: (additive: boolean, range: boolean) => void
  onRun: (stage: Stage) => void
  onDelete: () => void
}) {
  const { t } = useTranslation()
  const name = t('navigator.pageNumber', { number: index + 1 })
  const handle = useDraggable({ id: page.id, disabled: reorderDisabled })
  const { setNodeRef } = useDroppable({ id: page.id, disabled: reorderDisabled })
  // A press on the page's own buttons and menus doesn't drag it.
  const { onPointerDown, ...listeners } = handle.listeners ?? {}

  return (
    // A right-click on the page opens the menu its button does.
    <ContextMenu>
      <ContextMenuTrigger>
        <article
          ref={(element) => {
            handle.setNodeRef(element)
            setNodeRef(element)
          }}
          {...listeners}
          onPointerDown={(event) => {
            if (!(event.target as HTMLElement).closest('button,[role="menuitem"]')) {
              onPointerDown?.(event)
            }
          }}
          data-page={page.id}
          data-page-index={index}
          data-active={active}
          data-selected={selected}
          className={cn(
            'group grid cursor-default grid-cols-[48px_minmax(0,1fr)] gap-2.5 rounded-xl p-1.5 transition-colors select-none',
            active
              ? 'bg-primary/[0.09] hover:bg-primary/[0.09]'
              : selected
                ? 'bg-foreground/[0.06] hover:bg-foreground/[0.08]'
                : 'hover:bg-foreground/[0.045]',
            dragged && 'opacity-50',
            target && !dragged && 'ring-2 ring-primary/60',
          )}
          onClick={(event) => {
            if ((event.target as HTMLElement).closest('button,[role="menuitem"]')) return
            onSelect(event.ctrlKey || event.metaKey, event.shiftKey)
          }}
        >
          <div className='grid h-16 w-12 place-items-center overflow-hidden rounded-lg bg-[var(--surface-well)]'>
            {page.background ? (
              <PageThumbnail
                page={page.id}
                version={revision ?? page.background.file}
                label={name}
              />
            ) : (
              <span className='text-[9px] text-muted-foreground'>{t('navigator.noImage')}</span>
            )}
          </div>
          <div className='min-w-0 py-0.5'>
            <div className='flex items-start gap-1'>
              <span className='flex min-w-0 flex-1 items-center gap-1 text-[10px] font-medium'>
                <span className='truncate'>{name}</span>
                {failed && (
                  <span
                    className='size-1.5 shrink-0 rounded-full bg-destructive'
                    title={t('navigator.filter.failed')}
                  />
                )}
              </span>
              <DropdownMenu>
                <DropdownMenuTrigger
                  render={
                    <Button
                      variant='ghost'
                      size='icon-xs'
                      aria-label={t('navigator.actionsFor', { page: name })}
                      // Over the name's line, not below it, so the size sits close under the name.
                      className='-my-1.5 shrink-0 opacity-0 shadow-none group-hover:opacity-100 aria-expanded:opacity-100'
                    />
                  }
                >
                  <MoreHorizontal />
                </DropdownMenuTrigger>
                <DropdownMenuContent align='end' className={pageMenu}>
                  <PageActions
                    Item={DropdownMenuItem}
                    Separator={DropdownMenuSeparator}
                    count={actionCount}
                    onRun={onRun}
                    onDelete={onDelete}
                  />
                </DropdownMenuContent>
              </DropdownMenu>
            </div>
            <p className='mt-1.5 text-[9px] text-muted-foreground tabular-nums'>
              {page.size.width} × {page.size.height}
            </p>
            {/* Nothing on a page with no text found yet. */}
            {page.texts > 0 && <Translated translated={page.translated} total={page.texts} />}
          </div>
        </article>
      </ContextMenuTrigger>
      <ContextMenuContent className={pageMenu}>
        <PageActions
          Item={ContextMenuItem}
          Separator={ContextMenuSeparator}
          count={actionCount}
          onRun={onRun}
          onDelete={onDelete}
        />
      </ContextMenuContent>
    </ContextMenu>
  )
}

/** How many of a page's texts are translated, as a ring and a count, as a CAT tool's file list
 * shows each file's progress; the sentence it stands for is its label and its tooltip. */
function Translated({ translated, total }: { translated: number; total: number }) {
  const { t } = useTranslation()
  const label = t('navigator.translated', { translated, total })
  return (
    <Tooltip>
      <TooltipTrigger
        render={<span role='img' aria-label={label} />}
        className='mt-1 flex w-fit items-center gap-1 text-[9px] text-muted-foreground tabular-nums'
      >
        <svg viewBox='0 0 16 16' aria-hidden='true' className='size-3 -rotate-90'>
          <circle
            cx='8'
            cy='8'
            r='6.5'
            fill='none'
            strokeWidth='2'
            className='stroke-foreground/10'
          />
          {/* A path length of 1, so the dash is the translated share of the ring. */}
          <circle
            cx='8'
            cy='8'
            r='6.5'
            fill='none'
            strokeWidth='2'
            pathLength={1}
            strokeDasharray={`${translated / total} 1`}
            className='stroke-primary'
          />
        </svg>
        {translated} / {total}
      </TooltipTrigger>
      <TooltipContent side='right'>{label}</TooltipContent>
    </Tooltip>
  )
}

/** A compact menu, as the rail's import menu is. */
const pageMenu = 'w-auto min-w-20 border border-border/50 p-0.5 shadow-sm ring-0'
const pageMenuItem =
  'min-h-7 gap-1 px-1.5 py-0.5 text-[11px] [&_svg:not([class*="size-"])]:size-3.5'

/** A page's actions, as the items of the menu `Item` and `Separator` belong to: each pipeline
 * stage on the page alone, in the pipeline's order, then deleting it. */
function PageActions({
  Item,
  Separator,
  count,
  onRun,
  onDelete,
}: {
  Item: typeof DropdownMenuItem | typeof ContextMenuItem
  Separator: typeof DropdownMenuSeparator | typeof ContextMenuSeparator
  count: number
  onRun: (stage: Stage) => void
  onDelete: () => void
}) {
  const { t } = useTranslation()
  const suffix = count > 1 ? ` (${count})` : ''
  return (
    <>
      {pipelineStages.map((stage) => (
        <Item key={stage} className={pageMenuItem} onClick={() => onRun(stage)}>
          {t(`navigator.run.${stage}`)}
          {suffix}
        </Item>
      ))}
      <Separator />
      <Item variant='destructive' className={pageMenuItem} onClick={onDelete}>
        {t('navigator.delete')}
        {suffix}
      </Item>
    </>
  )
}

/** The page as it renders, fetched again when `version` changes. */
function PageThumbnail({ page, version, label }: { page: string; version: string; label: string }) {
  const { t } = useTranslation()
  const [source, setSource] = useState<string | null>(null)
  // Read once the page settles, not on every change of a stroke or a drag.
  const [settled] = useDebounce(version, 100)

  const thumbnail = useQuery({
    queryKey: [...thumbnailKey, page, settled],
    queryFn: async () => new Uint8Array(await commands.getPageThumbnail(page)),
    staleTime: Number.POSITIVE_INFINITY,
    notifyOnChangeProps: ['data'],
  }).data

  useEffect(() => {
    if (!thumbnail) return
    const url = URL.createObjectURL(new Blob([thumbnail.buffer], { type: 'image/webp' }))
    setSource(url)
    return () => {
      URL.revokeObjectURL(url)
    }
  }, [thumbnail])

  return (
    <div className='grid size-full place-items-center'>
      {source ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={source} alt={label} draggable={false} className='size-full object-contain' />
      ) : (
        <span className='text-[9px] text-muted-foreground'>{t('common.loading')}</span>
      )}
    </div>
  )
}
