'use client'

import { useMutation, useQueries } from '@tanstack/react-query'
import { defaultRangeExtractor, observeElementRect, useVirtualizer } from '@tanstack/react-virtual'
import {
  CaseSensitive,
  ChevronDown,
  ChevronUp,
  Filter,
  Languages,
  MoreHorizontal,
  Replace,
  Search,
  X,
} from 'lucide-react'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { CommitTextarea } from '@/components/controls/CommitTextarea'
import {
  findLayer,
  isBlockLayer,
  isLockedLayer,
  isTextLayer,
  plainText,
  type BlockLayer,
  type TextLayer,
} from '@/lib/document'
import { pagesKey, send, usePageStory, useProject } from '@/lib/queries'
import { deleteLayers, replaceTexts, setSourceText, setText } from '@/lib/scene'
import { useKoharuStore } from '@/lib/store'
import {
  commands,
  type LayerId,
  type Page,
  type PageId,
  type PageSummary,
} from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from '@koharu/ui/components/dropdown-menu'
import { Input } from '@koharu/ui/components/input'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'
import { cn } from '@koharu/ui/lib/utils'

interface PageStoryData {
  page: Page
  story: LayerId[]
}

interface StoryMatch {
  page: PageId
  pageIndex: number
  layer: LayerId
  locked: boolean
  /** Current editable text (block translation or text layer) when it matches `query`. */
  editable: string | null
}

const emptyPages: PageSummary[] = []

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

function containsQuery(text: string, query: string, matchCase: boolean): boolean {
  if (!query) return false
  return matchCase
    ? text.includes(query)
    : text.toLocaleLowerCase().includes(query.toLocaleLowerCase())
}

function replaceAllOccurrences(
  text: string,
  query: string,
  replacement: string,
  matchCase: boolean,
): string {
  if (!query) return text
  const pattern = new RegExp(escapeRegExp(query), matchCase ? 'g' : 'gi')
  return text.replace(pattern, () => replacement)
}

/** Every page's texts in page order, each page's in the scene's reading order, with optional
 * project-wide Find & Replace and untranslated-only filtering. */
export function StoryPanel() {
  const { t } = useTranslation()
  const project = useProject().data
  const pages = project?.pages ?? emptyPages
  const shown = project?.page ?? null
  const list = useRef<HTMLDivElement>(null)
  const [query, setQuery] = useState('')
  const [replacement, setReplacement] = useState('')
  const [showReplace, setShowReplace] = useState(false)
  const [matchCase, setMatchCase] = useState(false)
  const [untranslatedOnly, setUntranslatedOnly] = useState(false)
  const [matchCursor, setMatchCursor] = useState(0)

  const trimmed = query.length > 0 ? query : ''
  const visiblePages = useMemo(
    () =>
      pages
        .map((page, index) => ({ page, number: index + 1 }))
        .filter(
          ({ page }) => !untranslatedOnly || (page.texts > 0 && page.translated < page.texts),
        ),
    [pages, untranslatedOnly],
  )

  // Only prefetch all pages' story data once the user enters a search query, keeping normal
  // Story browsing strictly lazy.
  const storyQueries = useQueries({
    queries: trimmed
      ? visiblePages.map(({ page }) => ({
          queryKey: [...pagesKey, page.id] as const,
          queryFn: async (): Promise<PageStoryData> => {
            const [layers, story] = await Promise.all([
              commands.query({ query: 'get_page', page: page.id }),
              commands.query({ query: 'get_story', page: page.id }),
            ])
            return { page: layers as Page, story: story as LayerId[] }
          },
          staleTime: Number.POSITIVE_INFINITY,
        }))
      : [],
  })

  const matches = useMemo<StoryMatch[]>(() => {
    if (!trimmed) return []
    const found: StoryMatch[] = []
    for (let pageIndex = 0; pageIndex < visiblePages.length; pageIndex++) {
      const data = storyQueries[pageIndex]?.data
      const entry = visiblePages[pageIndex]
      if (!data || !entry) continue
      for (const id of data.story) {
        const placed = findLayer(data.page.layers, id)
        if (!placed || (!isBlockLayer(placed.layer) && !isTextLayer(placed.layer))) continue
        const layer = placed.layer
        if (untranslatedOnly && isBlockLayer(layer) && plainText(layer.translation).trim()) continue
        const locked = isLockedLayer(placed)
        const editableText = isBlockLayer(layer) ? plainText(layer.translation) : plainText(layer)
        const sourceText = isBlockLayer(layer) ? plainText(layer.source) : ''
        const editableHit = containsQuery(editableText, trimmed, matchCase)
        const sourceHit = containsQuery(sourceText, trimmed, matchCase)
        if (editableHit || sourceHit) {
          found.push({
            page: entry.page.id,
            pageIndex,
            layer: layer.id,
            locked,
            editable: editableHit ? editableText : null,
          })
        }
      }
    }
    return found
  }, [trimmed, visiblePages, storyQueries, untranslatedOnly, matchCase])

  const activeMatchIndex = matches.length > 0 ? matchCursor % matches.length : -1
  const activeMatch = activeMatchIndex >= 0 ? matches[activeMatchIndex] : null
  const matchingLayers = useMemo(() => new Set(matches.map((match) => match.layer)), [matches])

  // The page holding the focused field, kept mounted while it scrolls away, so an edit in
  // progress, or a composition, isn't lost with its field.
  const [focused, setFocused] = useState<PageId | null>(null)
  const focusedIndex = visiblePages.findIndex(({ page }) => page.id === focused)
  const virtualizer = useVirtualizer({
    count: visiblePages.length,
    getScrollElement: () => list.current,
    getItemKey: (index) => visiblePages[index]?.page.id ?? index,
    estimateSize: () => 160,
    overscan: 2,
    rangeExtractor: (range) => {
      const indexes = defaultRangeExtractor(range)
      return focusedIndex < 0 || indexes.includes(focusedIndex)
        ? indexes
        : [...indexes, focusedIndex].sort((a, b) => a - b)
    },
    initialRect: { width: 280, height: 600 },
    observeElementRect: (instance, callback) =>
      observeElementRect(instance, (rect) =>
        callback({ width: rect.width || 280, height: rect.height || 600 }),
      ),
  })

  const show = useShowPage()
  const jumpToMatch = (nextIndex: number) => {
    if (matches.length === 0) return
    const wrapped = ((nextIndex % matches.length) + matches.length) % matches.length
    setMatchCursor(wrapped)
    const match = matches[wrapped]
    if (!match) return
    virtualizer.scrollToIndex(match.pageIndex, { align: 'start' })
    const { selectLayers } = useKoharuStore.getState()
    if (match.page === shown) {
      selectLayers([match.layer])
    } else {
      show.mutate(match.page, { onSuccess: () => selectLayers([match.layer]) })
    }
  }

  const replaceCurrent = () => {
    if (!trimmed || !activeMatch || activeMatch.locked || activeMatch.editable === null) return
    const next = replaceAllOccurrences(activeMatch.editable, trimmed, replacement, matchCase)
    if (next !== activeMatch.editable) {
      send(setText, activeMatch.layer, next)
    }
    if (matches.length > 1) jumpToMatch(activeMatchIndex + 1)
  }

  const replaceable = useMemo(
    () =>
      trimmed
        ? matches
            .filter((match) => !match.locked && match.editable !== null)
            .map((match) => ({
              layer: match.layer,
              text: replaceAllOccurrences(match.editable!, trimmed, replacement, matchCase),
              previous: match.editable!,
            }))
            .filter((update) => update.text !== update.previous)
        : [],
    [matches, trimmed, replacement, matchCase],
  )

  const replaceAll = () => {
    if (replaceable.length === 0) return
    send(
      replaceTexts,
      replaceable.map(({ layer, text }) => ({ layer, text })),
    )
  }

  const shownIndex = visiblePages.findIndex(({ page }) => page.id === shown)
  useEffect(() => {
    if (shownIndex < 0 || list.current?.contains(document.activeElement)) return
    virtualizer.scrollToIndex(shownIndex, { align: 'start' })
  }, [shownIndex, virtualizer])

  // The selected text moves as its page and those before it load and are measured, each a render
  // of this list, so it's kept in view until the user scrolls.
  const selected = useKoharuStore((state) => state.selectedLayers)
  const following = useRef(true)
  useLayoutEffect(() => {
    following.current = true
  }, [selected])
  useLayoutEffect(() => {
    if (!following.current) return
    const text = list.current?.querySelector('[data-selected=true]')
    if (text && !text.contains(document.activeElement)) text.scrollIntoView({ block: 'nearest' })
  })

  if (pages.length === 0) {
    return (
      <p className='px-4 py-8 text-center text-[10px] leading-4 text-muted-foreground'>
        {t('inspector.selectPage')}
      </p>
    )
  }

  return (
    <div className='flex min-h-0 flex-1 flex-col'>
      <div className='grid shrink-0 gap-1 border-b border-border/60 px-2 py-1.5'>
        <div className='flex items-center gap-1'>
          <div className='relative flex min-w-0 flex-1 items-center'>
            <Search
              className='pointer-events-none absolute left-2 size-3 text-muted-foreground'
              aria-hidden='true'
            />
            <Input
              value={query}
              onChange={(event) => {
                setQuery(event.target.value)
                setMatchCursor(0)
              }}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && matches.length > 0) {
                  event.preventDefault()
                  jumpToMatch(event.shiftKey ? activeMatchIndex - 1 : activeMatchIndex + 1)
                }
              }}
              placeholder={t('story.searchPlaceholder')}
              aria-label={t('story.searchPlaceholder')}
              className='h-7 bg-background pr-6 pl-6 text-[11px]'
            />
            {query && (
              <button
                type='button'
                aria-label={t('common.clearSearch')}
                className='absolute right-1.5 text-muted-foreground hover:text-foreground'
                onClick={() => {
                  setQuery('')
                  setMatchCursor(0)
                }}
              >
                <X className='size-3' />
              </button>
            )}
          </div>
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type='button'
                  size='icon-xs'
                  variant='ghost'
                  aria-label={t('story.matchCase')}
                  aria-pressed={matchCase}
                  className='size-6 shrink-0 aria-pressed:bg-primary/15 aria-pressed:text-primary'
                  onClick={() => setMatchCase((value) => !value)}
                />
              }
            >
              <CaseSensitive className='size-3.5' />
            </TooltipTrigger>
            <TooltipContent side='bottom'>{t('story.matchCase')}</TooltipContent>
          </Tooltip>
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type='button'
                  size='icon-xs'
                  variant='ghost'
                  aria-label={t('story.toggleReplace')}
                  aria-pressed={showReplace}
                  className='size-6 shrink-0 aria-pressed:bg-primary/15 aria-pressed:text-primary'
                  onClick={() => setShowReplace((value) => !value)}
                />
              }
            >
              <Replace className='size-3.5' />
            </TooltipTrigger>
            <TooltipContent side='bottom'>{t('story.toggleReplace')}</TooltipContent>
          </Tooltip>
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type='button'
                  size='icon-xs'
                  variant='ghost'
                  aria-label={t('story.untranslatedOnly')}
                  aria-pressed={untranslatedOnly}
                  className='size-6 shrink-0 aria-pressed:bg-primary/15 aria-pressed:text-primary'
                  onClick={() => {
                    setUntranslatedOnly((value) => !value)
                    setMatchCursor(0)
                  }}
                />
              }
            >
              <Filter className='size-3' />
            </TooltipTrigger>
            <TooltipContent side='bottom'>{t('story.untranslatedOnly')}</TooltipContent>
          </Tooltip>
        </div>

        {trimmed && (
          <div className='flex items-center gap-1 text-[10px] text-muted-foreground'>
            <span className='tabular-nums'>
              {matches.length > 0
                ? `${activeMatchIndex + 1} / ${matches.length}`
                : t('story.noMatches')}
            </span>
            <div className='ml-auto flex items-center gap-0.5'>
              <Button
                type='button'
                size='icon-xs'
                variant='ghost'
                className='size-5'
                aria-label={t('story.previousMatch')}
                disabled={matches.length === 0}
                onClick={() => jumpToMatch(activeMatchIndex - 1)}
              >
                <ChevronUp className='size-3' />
              </Button>
              <Button
                type='button'
                size='icon-xs'
                variant='ghost'
                className='size-5'
                aria-label={t('story.nextMatch')}
                disabled={matches.length === 0}
                onClick={() => jumpToMatch(activeMatchIndex + 1)}
              >
                <ChevronDown className='size-3' />
              </Button>
            </div>
          </div>
        )}

        {showReplace && (
          <div className='flex items-center gap-1'>
            <Input
              value={replacement}
              onChange={(event) => setReplacement(event.target.value)}
              placeholder={t('story.replacePlaceholder')}
              aria-label={t('story.replacePlaceholder')}
              className='h-7 min-w-0 flex-1 bg-background px-2 text-[11px]'
            />
            <Button
              type='button'
              size='xs'
              variant='outline'
              disabled={
                !trimmed || !activeMatch || activeMatch.locked || activeMatch.editable === null
              }
              onClick={replaceCurrent}
            >
              {t('story.replace')}
            </Button>
            <Button
              type='button'
              size='xs'
              variant='outline'
              disabled={replaceable.length === 0}
              onClick={replaceAll}
            >
              {t('story.replaceAll')}
            </Button>
          </div>
        )}
      </div>

      {visiblePages.length === 0 ? (
        <p className='px-4 py-8 text-center text-[10px] leading-4 text-muted-foreground'>
          {t('inference.allTranslated')}
        </p>
      ) : (
        <ScrollArea
          className='min-h-0 flex-1'
          viewportClassName='p-1'
          viewportRef={list}
          onWheel={() => {
            following.current = false
          }}
          onPointerDown={() => {
            following.current = false
          }}
        >
          <div className='relative w-full' style={{ height: virtualizer.getTotalSize() }}>
            {virtualizer.getVirtualItems().map((item) => {
              const entry = visiblePages[item.index]
              if (!entry) return null
              return (
                <div
                  key={item.key}
                  className='absolute top-0 left-0 w-full'
                  style={{ transform: `translateY(${item.start}px)` }}
                  onFocus={() => setFocused(entry.page.id)}
                  onBlur={(event) => {
                    if (!event.currentTarget.contains(event.relatedTarget)) setFocused(null)
                  }}
                >
                  <StoryPage
                    page={entry.page.id}
                    number={entry.number}
                    rowIndex={item.index}
                    shown={entry.page.id === shown}
                    untranslatedOnly={untranslatedOnly}
                    matchingLayers={trimmed ? matchingLayers : null}
                    activeMatchLayer={activeMatch?.layer ?? null}
                    measure={virtualizer.measureElement}
                  />
                </div>
              )
            })}
          </div>
        </ScrollArea>
      )}
    </div>
  )
}

/** Shows a page on the canvas as clicking it in the page rail does: it alone selected among the
 * pages, and no layer. */
function useShowPage() {
  return useMutation({
    mutationFn: (page: PageId) => {
      const { selectPages, selectLayers } = useKoharuStore.getState()
      selectPages([page])
      selectLayers([])
      return commands.show(page, null)
    },
  })
}

/** A page's heading, which shows the page, and its texts, read when the list first reaches it. */
function StoryPage({
  page,
  number,
  rowIndex,
  shown,
  untranslatedOnly,
  matchingLayers,
  activeMatchLayer,
  measure,
}: {
  page: PageId
  number: number
  rowIndex: number
  shown: boolean
  untranslatedOnly: boolean
  matchingLayers: Set<LayerId> | null
  activeMatchLayer: LayerId | null
  measure: (node: Element | null) => void
}) {
  const { t } = useTranslation()
  const data = usePageStory(page).data
  const show = useShowPage()
  const texts = useMemo(
    () =>
      data
        ? data.story.flatMap((id, index) => {
            const placed = findLayer(data.page.layers, id)
            if (!placed || (!isBlockLayer(placed.layer) && !isTextLayer(placed.layer))) return []
            if (
              untranslatedOnly &&
              isBlockLayer(placed.layer) &&
              plainText(placed.layer.translation).trim()
            ) {
              return []
            }
            return [{ layer: placed.layer, locked: isLockedLayer(placed), number: index + 1 }]
          })
        : [],
    [data, untranslatedOnly],
  )

  return (
    <section ref={data ? measure : undefined} data-index={rowIndex} className='grid gap-1 pb-3'>
      <h3 data-shown={shown} className='pt-1'>
        <Button
          type='button'
          variant='ghost'
          size='xs'
          className='h-5 px-1 text-[10px] font-semibold text-muted-foreground hover:bg-primary/10 hover:text-foreground in-data-[shown=true]:text-primary'
          onClick={() => {
            if (!shown) show.mutate(page)
          }}
        >
          {t('navigator.pageNumber', { number })}
        </Button>
      </h3>
      {texts.map(({ layer, locked, number: readingNumber }) => (
        <StoryText
          key={layer.id}
          page={page}
          shown={shown}
          number={readingNumber}
          layer={layer}
          locked={locked}
          matched={matchingLayers ? matchingLayers.has(layer.id) : false}
          activeMatch={activeMatchLayer === layer.id}
        />
      ))}
      {data && texts.length === 0 && (
        <p className='px-1 text-[10px] leading-4 text-muted-foreground'>{t('story.noText')}</p>
      )}
    </section>
  )
}

function ReadingNumber({ number, sfx }: { number: number; sfx: boolean }) {
  return (
    <span
      className={cn(
        'inline-grid h-4 min-w-4 place-items-center rounded-full border border-primary px-1 text-[9px] leading-none font-semibold tabular-nums',
        sfx ? 'bg-background text-primary' : 'bg-primary text-primary-foreground',
      )}
    >
      {number}
    </span>
  )
}

function StoryText({
  page,
  shown,
  number,
  layer,
  locked,
  matched,
  activeMatch,
}: {
  page: PageId
  shown: boolean
  number: number
  layer: BlockLayer | TextLayer
  locked: boolean
  matched: boolean
  activeMatch: boolean
}) {
  const { t } = useTranslation()
  const ids = isBlockLayer(layer)
    ? [layer.id, layer.cleanup?.id, layer.mask?.id].filter((id): id is LayerId => id !== undefined)
    : [layer.id]
  const selected = useKoharuStore((state) =>
    state.selectedLayers.some((selected) => ids.includes(selected)),
  )
  const setStoryHover = useKoharuStore((state) => state.setStoryHover)
  const show = useShowPage()

  const focus = () => {
    const { selectedLayers, selectLayers } = useKoharuStore.getState()
    if (shown) {
      if (!selectedLayers.includes(layer.id)) selectLayers([layer.id])
      return
    }
    show.mutate(page, { onSuccess: () => selectLayers([layer.id]) })
  }

  const removal = useMutation({
    mutationFn: () => deleteLayers([layer.id]),
    onSuccess: () => {
      const { selectedLayers, selectLayers } = useKoharuStore.getState()
      selectLayers(selectedLayers.filter((selected) => !ids.includes(selected)))
    },
  })

  const name = plainText(isBlockLayer(layer) ? (layer.translation ?? layer.source) : layer)
  const kernel = isBlockLayer(layer) ? layer.translation?.style?.kernel : undefined
  const kind =
    [
      isBlockLayer(layer) && layer.role === 'sfx' ? t('story.sfx') : null,
      kernel && kernel !== 'antique' ? t(`styles.kernels.${kernel}`) : null,
    ]
      .filter(Boolean)
      .join(' · ') || null
  const field =
    'min-h-8 w-full max-w-full min-w-0 resize-none overflow-hidden rounded-md bg-background px-1.5 py-1 text-[12px] leading-4 md:text-[12px]'
  return (
    <div
      data-selected={selected}
      data-matched={matched || undefined}
      className={cn(
        'group grid grid-cols-[auto_minmax(0,1fr)] gap-1 rounded-md p-1 data-[selected=true]:bg-accent',
        activeMatch ? 'ring-1 ring-primary' : matched && 'bg-primary/[0.06] ring-1 ring-primary/30',
      )}
      onFocus={focus}
      onPointerEnter={() => shown && setStoryHover(layer.id)}
      onPointerLeave={() => setStoryHover(null)}
    >
      <div className='flex flex-col items-center gap-1'>
        <ReadingNumber number={number} sfx={isBlockLayer(layer) && layer.role === 'sfx'} />
        {isBlockLayer(layer) && (
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type='button'
                  variant='outline'
                  size='icon-xs'
                  aria-label={t('story.translate', { name: plainText(layer.source) })}
                  disabled={locked}
                  className='size-5 rounded-md border-primary/20 bg-primary/15 text-accent-foreground opacity-0 group-hover:opacity-100 group-data-[selected=true]:opacity-100 hover:bg-primary/25 hover:text-accent-foreground focus-visible:opacity-100 dark:border-primary/30 dark:bg-primary/25 dark:hover:bg-primary/35'
                  onClick={() =>
                    send(commands.runPipeline, { blocks: [layer.id] }, ['translate'], false)
                  }
                />
              }
            >
              <Languages className='size-3' />
            </TooltipTrigger>
            <TooltipContent side='left'>
              {t('story.translate', { name: plainText(layer.source) })}
            </TooltipContent>
          </Tooltip>
        )}
        <DropdownMenu>
          <DropdownMenuTrigger
            render={
              <Button
                type='button'
                variant='outline'
                size='icon-xs'
                aria-label={t('navigator.actionsFor', { page: name })}
                className='size-5 rounded-md text-muted-foreground opacity-0 group-hover:opacity-100 group-data-[selected=true]:opacity-100 focus-visible:opacity-100 aria-expanded:opacity-100'
              />
            }
          >
            <MoreHorizontal className='size-3' />
          </DropdownMenuTrigger>
          <DropdownMenuContent align='start' className='w-auto min-w-20'>
            {isBlockLayer(layer) &&
              (['recognize', 'inpaint'] as const).map((stage) => (
                <DropdownMenuItem
                  key={stage}
                  disabled={locked}
                  onClick={() => send(commands.runPipeline, { blocks: [layer.id] }, [stage], false)}
                >
                  {t(`phase.${stage}`)}
                </DropdownMenuItem>
              ))}
            <DropdownMenuItem
              variant='destructive'
              disabled={locked}
              onClick={() => removal.mutate()}
            >
              {t('navigator.delete')}
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
      <div className='grid min-w-0 gap-1'>
        {isBlockLayer(layer) ? (
          <>
            {kind && (
              <span className='px-0.5 text-[8px] font-medium tracking-[0.06em] text-muted-foreground uppercase'>
                {kind}
              </span>
            )}
            <CommitTextarea
              aria-label={t('layers.sourceLabel', { name })}
              placeholder={t('inspector.source')}
              wrap='soft'
              disabled={locked}
              className={`${field} text-muted-foreground`}
              value={plainText(layer.source)}
              onCommit={(text) => send(setSourceText, layer.id, text)}
            />
            <CommitTextarea
              aria-label={t('layers.translationLabel', { name })}
              placeholder={t('inspector.translation')}
              wrap='soft'
              disabled={locked}
              className={`${field} border-primary/25`}
              value={plainText(layer.translation)}
              onCommit={(text) => send(setText, layer.id, text)}
            />
          </>
        ) : (
          <CommitTextarea
            aria-label={t('layers.textLabel', { name })}
            placeholder={t('inspector.text')}
            wrap='soft'
            disabled={locked}
            className={field}
            value={plainText(layer)}
            onCommit={(text) => send(setText, layer.id, text)}
          />
        )}
      </div>
    </div>
  )
}
