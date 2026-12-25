'use client'

import { useQuery } from '@tanstack/react-query'
import { observeElementRect, useVirtualizer } from '@tanstack/react-virtual'
import {
  ArrowLeftRight,
  BookOpen,
  Columns2,
  Eye,
  File,
  GalleryVertical,
  Maximize,
  Maximize2,
  MoveHorizontal,
} from 'lucide-react'
import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type PointerEvent,
  type WheelEvent,
} from 'react'
import { useHotkeys } from 'react-hotkeys-hook'
import { useTranslation } from 'react-i18next'

import { useCanvasViewport } from '@/components/editor/CanvasWorkspace'
import { useGallery } from '@/lib/gallery'
import { flushPendingPageRevisions, readerImageKey, send, useProject } from '@/lib/queries'
import { pressesSpace, useShortcut } from '@/lib/shortcuts'
import {
  isPageAwaitingTranslation,
  useKoharuStore,
  type CanvasColor,
  type ReaderFit,
  type ReaderLayout,
} from '@/lib/store'
import {
  commands,
  type FacingPage,
  type PageId,
  type PageSide,
  type PageSummary,
} from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import { Slider } from '@koharu/ui/components/slider'
import { cn } from '@koharu/ui/lib/utils'

/** How near the bottom, in pixels, the pointer brings up the page indicator. */
const indicatorReach = 80

/** The way pages turn when the chapter doesn't say, a viewer's own choice. */
const directionKey = 'koharu.reader.direction'
type Turning = 'rtl' | 'ltr'

/** A spread: the indexes of the pages it shows side by side, in reading order. */
type Spread = number[]

const canvasBackgrounds: Record<Exclude<CanvasColor, 'default' | 'custom'>, string> = {
  black: '#000000',
  darkGray: '#404040',
  mediumGray: '#808080',
  lightGray: '#c0c0c0',
}

/** The chapter's `count` pages as a book's spreads: the first page alone when it stands alone, as a
 * cover does, then two at a time. */
function spreads(count: number, firstAlone: boolean): Spread[] {
  const paired: Spread[] = firstAlone && count > 0 ? [[0]] : []
  for (let index = paired.length; index < count; index += 2) {
    paired.push(index + 1 < count ? [index, index + 1] : [index])
  }
  return paired
}

/** Whether a chapter's first page stands alone in a spread. */
function standsAlone(side: PageSide | null | undefined, direction: Turning): boolean {
  if (!side) return true
  return direction === 'rtl' ? side === 'left' : side === 'right'
}

function storedDirection(): Turning {
  try {
    return window.localStorage.getItem(directionKey) === 'ltr' ? 'ltr' : 'rtl'
  } catch {
    return 'rtl'
  }
}

/** The reader: continuous vertical scroll fitted to width by default, with single-page and
 * two-page spread modes, fit width / fit window toggle, Original (\) peek, and a page scrubber. */
export function Reader() {
  const { t } = useTranslation()
  const container = useRef<HTMLDivElement>(null)
  const project = useProject().data
  const pages = project?.pages ?? []
  const revisions = project?.revisions ?? {}
  const index = pages.findIndex((page) => page.id === project?.page)
  const reading = useGallery((state) => (project ? state.readings[project.name] : undefined))
  const [preferred, setPreferred] = useState<Turning>(storedDirection)
  const readerLayout = useKoharuStore((state) => state.readerLayout)
  const setReaderLayout = useKoharuStore((state) => state.setReaderLayout)
  const readerFit = useKoharuStore((state) => state.readerFit)
  const setReaderFit = useKoharuStore((state) => state.setReaderFit)
  const readerBorderless = useKoharuStore((state) => state.readerBorderless)
  const setReaderBorderless = useKoharuStore((state) => state.setReaderBorderless)
  const [original, setOriginal] = useState(false)
  const [shifted, setShifted] = useState(false)

  // A chapter's own direction wins; a webtoon's strip turns forward downward and to the right.
  const direction: Turning =
    reading?.direction === 'rtl' ? 'rtl' : reading?.direction ? 'ltr' : preferred

  const [wide, setWide] = useState(false)
  useLayoutEffect(() => {
    const element = container.current
    if (!element) return
    const measure = () => {
      const { width, height } = element.getBoundingClientRect()
      setWide(width > height)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useShortcut('original', () => setOriginal((current) => !current), { preventDefault: true })
  useHotkeys('escape', () => setReaderBorderless(false), {
    enabled: readerBorderless,
    preventDefault: true,
    ignoreEventWhen: () => document.querySelector('[role="menu"], [role="dialog"]') !== null,
  })

  const canSpread = wide && reading?.direction !== 'vertical'
  const effectiveLayout: ReaderLayout =
    readerLayout === 'spread' && !canSpread ? 'single' : readerLayout
  const firstAlone = standsAlone(reading?.firstPage, direction) !== shifted

  const flip = () => {
    const next: Turning = preferred === 'rtl' ? 'ltr' : 'rtl'
    setPreferred(next)
    try {
      window.localStorage.setItem(directionKey, next)
    } catch {
      // A viewer without storage keeps it for now only.
    }
  }

  const [indicating, setIndicating] = useState(false)
  const [barHovered, setBarHovered] = useState(false)
  const point = (event: PointerEvent) => {
    const bottom = event.currentTarget.getBoundingClientRect().bottom
    setIndicating(bottom - event.clientY < indicatorReach)
  }

  const barVisible = indicating || barHovered

  return (
    <div
      ref={container}
      className='relative h-full min-h-0 bg-transparent'
      onPointerMove={point}
      onPointerLeave={() => {
        setIndicating(false)
        setBarHovered(false)
      }}
    >
      {effectiveLayout === 'continuous' ? (
        <ContinuousReader
          pages={pages}
          revisions={revisions}
          initialIndex={Math.max(0, index)}
          projectPage={project?.page ?? null}
          readerFit={readerFit}
          original={original}
          direction={direction}
          canSpread={canSpread}
          readerLayout={readerLayout}
          readerBorderless={readerBorderless}
          barVisible={barVisible}
          onBarHoverChange={setBarHovered}
          onLayoutChange={setReaderLayout}
          onFitChange={setReaderFit}
          onBorderlessToggle={() => setReaderBorderless(!readerBorderless)}
          onOriginalToggle={() => setOriginal((current) => !current)}
          onFlip={flip}
          showDirection={false}
          preferred={preferred}
        />
      ) : (
        <PagedReader
          pages={pages}
          index={index}
          projectPage={project?.page ?? null}
          direction={direction}
          canSpread={canSpread}
          spreading={effectiveLayout === 'spread'}
          firstAlone={firstAlone}
          readerLayout={readerLayout}
          readerFit={readerFit}
          readerBorderless={readerBorderless}
          original={original}
          barVisible={barVisible}
          onBarHoverChange={setBarHovered}
          onLayoutChange={setReaderLayout}
          onFitChange={setReaderFit}
          onBorderlessToggle={() => setReaderBorderless(!readerBorderless)}
          onShiftToggle={() => setShifted((current) => !current)}
          onOriginalToggle={() => setOriginal((current) => !current)}
          onFlip={flip}
          showDirection={!reading?.direction}
          preferred={preferred}
        />
      )}
      {pages.length === 0 && (
        <div className='pointer-events-none absolute inset-0 grid place-items-center'>
          <p className='text-[12px] text-muted-foreground'>{t('reader.noPages')}</p>
        </div>
      )}
    </div>
  )
}

interface BarSharedProps {
  canSpread: boolean
  readerLayout: ReaderLayout
  readerFit: ReaderFit
  readerBorderless: boolean
  original: boolean
  barVisible: boolean
  onBarHoverChange: (hovered: boolean) => void
  onLayoutChange: (layout: ReaderLayout) => void
  onFitChange: (fit: ReaderFit) => void
  onBorderlessToggle: () => void
  onOriginalToggle: () => void
  onFlip: () => void
  showDirection: boolean
  preferred: Turning
}

function ContinuousReader({
  pages,
  revisions,
  initialIndex,
  projectPage,
  readerFit,
  original,
  direction,
  canSpread,
  readerLayout,
  readerBorderless,
  barVisible,
  onBarHoverChange,
  onLayoutChange,
  onFitChange,
  onBorderlessToggle,
  onOriginalToggle,
  onFlip,
  showDirection,
  preferred,
}: BarSharedProps & {
  pages: PageSummary[]
  revisions: Record<PageId, string>
  initialIndex: number
  projectPage: PageId | null
  direction: Turning
}) {
  const scrollRef = useRef<HTMLDivElement>(null)
  const canvasColor = useKoharuStore((state) => state.canvasColor)
  const customCanvasColor = useKoharuStore((state) => state.customCanvasColor)
  const background =
    canvasColor === 'default'
      ? 'var(--surface-canvas)'
      : canvasColor === 'custom'
        ? customCanvasColor
        : canvasBackgrounds[canvasColor]

  const [viewport, setViewport] = useState({ width: 0, height: 0 })
  useLayoutEffect(() => {
    const element = scrollRef.current
    if (!element) return
    const measure = () => {
      const width = element.clientWidth
      const height = element.clientHeight
      if (width > 0 && height > 0) {
        setViewport((prev) =>
          Math.abs(prev.width - width) < 0.5 && Math.abs(prev.height - height) < 0.5
            ? prev
            : { width, height },
        )
      }
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  const [currentIndex, setCurrentIndex] = useState(initialIndex)
  const activeIndexRef = useRef(initialIndex)
  const syncedPageRef = useRef<PageId | null>(projectPage)
  const syncTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const pagesRef = useRef(pages)
  pagesRef.current = pages

  const itemDimensions = useCallback(
    (pageIndex: number) => {
      const page = pages[pageIndex]
      const vw = viewport.width || 1024
      const vh = viewport.height || 768
      if (!page) return { width: vw, height: vh }
      const rawW = Math.max(1, page.size.width)
      const rawH = Math.max(1, page.size.height)
      if (readerFit === 'width') {
        return { width: vw, height: Math.max(1, Math.round((vw * rawH) / rawW)) }
      }
      const scale = Math.min(vw / rawW, vh / rawH)
      return {
        width: Math.max(1, Math.round(rawW * scale)),
        height: Math.max(1, Math.round(rawH * scale)),
      }
    },
    [pages, viewport.width, viewport.height, readerFit],
  )

  const gap = readerFit === 'window' && !readerBorderless ? 12 : 0
  const virtualizer = useVirtualizer({
    count: pages.length,
    getScrollElement: () => scrollRef.current,
    getItemKey: (i) => pages[i]?.id ?? i,
    estimateSize: (i) => itemDimensions(i).height,
    gap,
    overscan: 2,
    initialRect: { width: 1024, height: 768 },
    observeElementRect: (instance, callback) =>
      observeElementRect(instance, (rect) =>
        callback({ width: rect.width || 1024, height: rect.height || 768 }),
      ),
  })

  // Keep layout measurements in sync when the viewport or fit mode changes, preserving reading position.
  const prevFitRef = useRef(readerFit)
  const prevWidthRef = useRef(0)
  const initializedRef = useRef(false)
  useLayoutEffect(() => {
    virtualizer.measure()
    if (pages.length === 0 || viewport.width === 0) return
    if (!initializedRef.current) {
      initializedRef.current = true
      prevWidthRef.current = viewport.width
      const start = Math.min(pages.length - 1, Math.max(0, initialIndex))
      activeIndexRef.current = start
      setCurrentIndex(start)
      if (start > 0) virtualizer.scrollToIndex(start, { align: 'start' })
    } else if (prevFitRef.current !== readerFit) {
      prevFitRef.current = readerFit
      prevWidthRef.current = viewport.width
      const keep = Math.min(pages.length - 1, Math.max(0, activeIndexRef.current))
      virtualizer.scrollToIndex(keep, { align: 'start' })
    } else if (prevWidthRef.current > 0 && prevWidthRef.current !== viewport.width) {
      const ratio = viewport.width / prevWidthRef.current
      prevWidthRef.current = viewport.width
      if (readerFit === 'width' && scrollRef.current) {
        scrollRef.current.scrollTop *= ratio
      }
    } else if (activeIndexRef.current >= pages.length) {
      const clamped = pages.length - 1
      activeIndexRef.current = clamped
      setCurrentIndex(clamped)
    }
  }, [virtualizer, pages.length, viewport.width, viewport.height, readerFit, initialIndex])

  const scheduleSync = useCallback((pageId: PageId) => {
    if (syncTimerRef.current !== null) clearTimeout(syncTimerRef.current)
    syncTimerRef.current = setTimeout(() => {
      syncTimerRef.current = null
      if (syncedPageRef.current !== pageId) {
        syncedPageRef.current = pageId
        send(commands.show, pageId, null)
      }
    }, 200)
  }, [])

  // Flush any background pipeline revisions buffered before Read mode mounted,
  // and sync the page the reader scrolled to when leaving continuous mode.
  useEffect(() => {
    flushPendingPageRevisions()
    return () => {
      if (syncTimerRef.current !== null) clearTimeout(syncTimerRef.current)
      const latest = pagesRef.current[activeIndexRef.current]
      if (latest && syncedPageRef.current !== latest.id) {
        syncedPageRef.current = latest.id
        send(commands.show, latest.id, null)
      }
    }
  }, [])

  const handleScroll = useCallback(() => {
    const element = scrollRef.current
    if (!element || pages.length === 0) return
    const items = virtualizer.getVirtualItems()
    if (items.length === 0) return
    let nextIndex = activeIndexRef.current
    if (element.scrollTop + element.clientHeight >= element.scrollHeight - 2) {
      nextIndex = pages.length - 1
    } else {
      const probe = element.scrollTop + element.clientHeight * 0.35
      const hit =
        items.find((item) => item.start <= probe && item.end >= probe) ??
        items.reduce((best, item) =>
          Math.abs(item.start - probe) < Math.abs(best.start - probe) ? item : best,
        )
      nextIndex = hit.index
    }
    if (nextIndex !== activeIndexRef.current) {
      activeIndexRef.current = nextIndex
      setCurrentIndex(nextIndex)
      const page = pages[nextIndex]
      if (page) scheduleSync(page.id)
    }
  }, [pages, virtualizer, scheduleSync])

  const jumpTo = useCallback(
    (target: number) => {
      if (pages.length === 0) return
      const clamped = Math.min(pages.length - 1, Math.max(0, target))
      activeIndexRef.current = clamped
      setCurrentIndex(clamped)
      virtualizer.scrollToIndex(clamped, { align: 'start' })
      const page = pages[clamped]
      if (page) scheduleSync(page.id)
    },
    [pages, virtualizer, scheduleSync],
  )

  const scrollStep = useCallback((pixels: number) => {
    scrollRef.current?.scrollBy({ top: pixels })
  }, [])

  const forwardKey = direction === 'rtl' ? 'arrowleft' : 'arrowright'
  const backwardKey = direction === 'rtl' ? 'arrowright' : 'arrowleft'
  useHotkeys('arrowdown', () => scrollStep(160), { preventDefault: true })
  useHotkeys('arrowup', () => scrollStep(-160), { preventDefault: true })
  useHotkeys(
    'pagedown',
    () => scrollStep(Math.round((scrollRef.current?.clientHeight ?? 600) * 0.85)),
    {
      preventDefault: true,
    },
  )
  useHotkeys(
    'space',
    () => scrollStep(Math.round((scrollRef.current?.clientHeight ?? 600) * 0.85)),
    { preventDefault: true, ignoreEventWhen: pressesSpace },
  )
  useHotkeys(
    'pageup',
    () => scrollStep(-Math.round((scrollRef.current?.clientHeight ?? 600) * 0.85)),
    {
      preventDefault: true,
    },
  )
  useHotkeys(forwardKey, () => jumpTo(activeIndexRef.current + 1), { preventDefault: true })
  useHotkeys(backwardKey, () => jumpTo(activeIndexRef.current - 1), { preventDefault: true })
  useHotkeys('home', () => jumpTo(0), { preventDefault: true })
  useHotkeys('end', () => jumpTo(pages.length - 1), { preventDefault: true })

  return (
    <>
      <div
        ref={scrollRef}
        data-testid='reader-continuous'
        onScroll={handleScroll}
        className='absolute inset-0 overflow-x-hidden overflow-y-auto outline-none'
        style={{ backgroundColor: background }}
      >
        <div className='relative mx-auto w-full' style={{ height: virtualizer.getTotalSize() }}>
          {virtualizer.getVirtualItems().map((virtualRow) => {
            const page = pages[virtualRow.index]
            if (!page) return null
            const { width, height } = itemDimensions(virtualRow.index)
            return (
              <div
                key={virtualRow.key}
                data-index={virtualRow.index}
                className='absolute top-0 left-0 flex w-full justify-center'
                style={{
                  height,
                  transform: `translateY(${virtualRow.start}px)`,
                }}
              >
                <ReaderPageImage
                  page={page}
                  index={virtualRow.index}
                  revision={revisions[page.id]}
                  original={original}
                  width={width}
                  height={height}
                />
              </div>
            )
          })}
        </div>
      </div>
      <ReaderBar
        pageLabel={pages.length === 0 ? null : `${currentIndex + 1} / ${pages.length}`}
        sliderMax={Math.max(0, pages.length - 1)}
        sliderValue={currentIndex}
        onSliderChange={jumpTo}
        canSpread={canSpread}
        spreading={false}
        firstAlone={false}
        readerLayout={readerLayout}
        readerFit={readerFit}
        readerBorderless={readerBorderless}
        original={original}
        barVisible={barVisible}
        onBarHoverChange={onBarHoverChange}
        onLayoutChange={onLayoutChange}
        onFitChange={onFitChange}
        onBorderlessToggle={onBorderlessToggle}
        onOriginalToggle={onOriginalToggle}
        onFlip={onFlip}
        showDirection={showDirection}
        preferred={preferred}
      />
    </>
  )
}

function ReaderPageImage({
  page,
  index,
  revision,
  original,
  width,
  height,
}: {
  page: PageSummary
  index: number
  revision: string | undefined
  original: boolean
  width: number
  height: number
}) {
  const { t } = useTranslation()
  const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1
  const maxWidth = Math.min(4096, Math.max(512, Math.ceil((width * dpr) / 256) * 256))
  const [source, setSource] = useState<string | null>(null)
  const sourceRef = useRef<string | null>(null)

  const awaitingTranslation = useKoharuStore((state) => isPageAwaitingTranslation(page, state.jobs))
  const effectiveOriginal = original || awaitingTranslation
  const backgroundKey = page.background
    ? `orig:${page.background.file}:${page.background.visible ? '1' : '0'}:${
        page.background.region
          ? `${page.background.region.x},${page.background.region.y},${page.background.region.width},${page.background.region.height}`
          : ''
      }`
    : null
  const imageVersion = effectiveOriginal ? (backgroundKey ?? revision ?? '') : (revision ?? '')

  const imageBytes = useQuery({
    queryKey: [...readerImageKey, page.id, imageVersion, effectiveOriginal, maxWidth],
    queryFn: async () =>
      new Uint8Array(await commands.getPageImage(page.id, effectiveOriginal, maxWidth)),
    staleTime: Number.POSITIVE_INFINITY,
    gcTime: 60_000,
    notifyOnChangeProps: ['data'],
  }).data

  useEffect(() => {
    if (!imageBytes) return
    const nextUrl = URL.createObjectURL(new Blob([imageBytes.buffer], { type: 'image/jpeg' }))
    const previous = sourceRef.current
    sourceRef.current = nextUrl
    setSource(nextUrl)
    if (previous) URL.revokeObjectURL(previous)
  }, [imageBytes])

  useEffect(() => {
    return () => {
      if (sourceRef.current) {
        URL.revokeObjectURL(sourceRef.current)
        sourceRef.current = null
      }
    }
  }, [])

  return (
    <div
      className='relative flex items-center justify-center overflow-hidden bg-white/[0.03]'
      style={{ width, height }}
    >
      {source ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img
          src={source}
          alt={t('navigator.pageNumber', { number: index + 1 })}
          draggable={false}
          className='block size-full object-contain select-none'
        />
      ) : (
        <span className='text-[11px] text-muted-foreground tabular-nums'>
          {t('navigator.pageNumber', { number: index + 1 })}
        </span>
      )}
    </div>
  )
}

function PagedReader({
  pages,
  index,
  projectPage,
  direction,
  canSpread,
  spreading,
  firstAlone,
  readerLayout,
  readerFit,
  readerBorderless,
  original,
  barVisible,
  onBarHoverChange,
  onLayoutChange,
  onFitChange,
  onBorderlessToggle,
  onShiftToggle,
  onOriginalToggle,
  onFlip,
  showDirection,
  preferred,
}: BarSharedProps & {
  pages: PageSummary[]
  index: number
  projectPage: PageId | null
  direction: Turning
  spreading: boolean
  firstAlone: boolean
  onShiftToggle: () => void
}) {
  const { t } = useTranslation()
  const surface = useRef<HTMLDivElement>(null)
  useCanvasViewport(surface)

  const spreadsShown = spreading
    ? spreads(pages.length, firstAlone)
    : pages.map((_, page) => [page])
  const at = spreadsShown.findIndex((spread) => spread.includes(index))
  const spread = spreadsShown[at]
  const awaitingTranslation = useKoharuStore((state) => {
    if (!spread || spread.length === 0) return false
    return spread.every((pageIndex) => {
      const candidate = pages[pageIndex]
      return candidate ? isPageAwaitingTranslation(candidate, state.jobs) : false
    })
  })
  const effectiveOriginal = original || awaitingTranslation

  useEffect(() => {
    send(commands.setOriginal, effectiveOriginal)
    return () => send(commands.setOriginal, false)
  }, [effectiveOriginal])

  // What a click on the left half and on the right half turns by.
  const [left, right] = direction === 'rtl' ? [1, -1] : [-1, 1]

  const facing = (spread: Spread): FacingPage | null => {
    const page = spread[1] === undefined ? undefined : pages[spread[1]]
    return page ? { page: page.id, side: direction === 'rtl' ? 'left' : 'right' } : null
  }
  const sent = useRef<{ page: PageId; facing: string | null } | null>(null)
  const show = (spread: Spread | undefined) => {
    const page = spread && pages[spread[0]]
    if (!page) return
    const beside = facing(spread)
    sent.current = { page: page.id, facing: beside && `${beside.page}:${beside.side}` }
    send(commands.show, page.id, beside)
  }
  const turn = (by: number) => show(spreadsShown[at + by])
  const wanted = spread && facing(spread)
  const wantedKey = wanted ? `${wanted.page}:${wanted.side}` : null
  const first = spread && pages[spread[0]]?.id

  useEffect(() => {
    if (!projectPage || !first) return
    const shownFacing = sent.current?.page === projectPage ? sent.current.facing : null
    if (first === projectPage && wantedKey === shownFacing) return
    show(spread)
  })
  useEffect(
    () => () => {
      const shown = sent.current
      if (shown?.facing) send(commands.show, shown.page, null)
    },
    [],
  )
  useEffect(() => {
    if (!projectPage) return
    send(readerFit === 'width' ? commands.fitWidth : commands.fit)
  }, [projectPage, readerFit, spreading, firstAlone])

  const forwardKey = direction === 'rtl' ? 'arrowleft' : 'arrowright'
  const backwardKey = direction === 'rtl' ? 'arrowright' : 'arrowleft'
  useHotkeys([forwardKey, 'arrowdown', 'pagedown'], () => turn(1), { preventDefault: true })
  useHotkeys('space', () => turn(1), { preventDefault: true, ignoreEventWhen: pressesSpace })
  useHotkeys([backwardKey, 'arrowup', 'pageup'], () => turn(-1), { preventDefault: true })
  useHotkeys('home', () => show(spreadsShown[0]), { preventDefault: true })
  useHotkeys('end', () => show(spreadsShown.at(-1)), { preventDefault: true })

  // In Fit Window, one turn per wheel gesture; in Fit Width, scroll vertically and turn past edges.
  const wheeling = useRef(0)
  const overscroll = useRef(0)
  const wheel = (event: WheelEvent) => {
    if (Math.abs(event.deltaY) < 4) return
    if (readerFit === 'width') {
      const camera = useKoharuStore.getState().camera
      const rect = surface.current?.getBoundingClientRect()
      const currentSpread = spreadsShown[at]
      const pageHeight = currentSpread
        ? Math.max(...currentSpread.map((i) => pages[i]?.size.height ?? 0))
        : 0
      const scaledHeight = camera ? pageHeight * camera.zoom : 0
      const vh = rect?.height ?? 0
      const fitsVertically = scaledHeight <= vh + 1
      const atBottom = fitsVertically || (camera !== null && camera.y + scaledHeight <= vh + 2)
      const atTop = fitsVertically || (camera !== null && camera.y >= -2)
      const movingPastEdge = (event.deltaY > 0 && atBottom) || (event.deltaY < 0 && atTop)

      if (!movingPastEdge) {
        overscroll.current = 0
        send(commands.scroll, event.deltaX, event.deltaY)
        return
      }
      const now = performance.now()
      if (overscroll.current * event.deltaY < 0) overscroll.current = 0
      overscroll.current += event.deltaY
      if (now - wheeling.current >= 300 && Math.abs(overscroll.current) >= 100) {
        wheeling.current = now
        overscroll.current = 0
        turn(event.deltaY > 0 ? 1 : -1)
      }
      return
    }
    const now = performance.now()
    if (now - wheeling.current < 250) return
    wheeling.current = now
    turn(event.deltaY > 0 ? 1 : -1)
  }

  return (
    <>
      <div ref={surface} className='absolute inset-0' onWheel={wheel}>
        <button
          type='button'
          aria-label={left > 0 ? t('reader.next') : t('reader.previous')}
          className='absolute inset-y-0 left-0 w-1/2 cursor-default bg-black/[0.004] outline-none'
          onClick={() => turn(left)}
        />
        <button
          type='button'
          aria-label={right > 0 ? t('reader.next') : t('reader.previous')}
          className='absolute inset-y-0 right-0 w-1/2 cursor-default bg-black/[0.004] outline-none'
          onClick={() => turn(right)}
        />
      </div>
      <ReaderBar
        pageLabel={
          pages.length === 0
            ? null
            : `${spread && spread.length > 1 ? `${spread[0] + 1}–${spread[1] + 1}` : index + 1} / ${pages.length}`
        }
        sliderMax={Math.max(0, spreadsShown.length - 1)}
        sliderValue={Math.max(0, at)}
        onSliderChange={(value) => show(spreadsShown[value])}
        canSpread={canSpread}
        spreading={spreading}
        firstAlone={firstAlone}
        readerLayout={readerLayout}
        readerFit={readerFit}
        readerBorderless={readerBorderless}
        original={original}
        barVisible={barVisible}
        onBarHoverChange={onBarHoverChange}
        onLayoutChange={onLayoutChange}
        onFitChange={onFitChange}
        onBorderlessToggle={onBorderlessToggle}
        onShiftToggle={onShiftToggle}
        onOriginalToggle={onOriginalToggle}
        onFlip={onFlip}
        showDirection={showDirection}
        preferred={preferred}
      />
    </>
  )
}

function ReaderBar({
  pageLabel,
  sliderMax,
  sliderValue,
  onSliderChange,
  canSpread,
  spreading,
  firstAlone,
  readerLayout,
  readerFit,
  readerBorderless,
  original,
  barVisible,
  onBarHoverChange,
  onLayoutChange,
  onFitChange,
  onBorderlessToggle,
  onShiftToggle,
  onOriginalToggle,
  onFlip,
  showDirection,
  preferred,
}: BarSharedProps & {
  pageLabel: string | null
  sliderMax: number
  sliderValue: number
  onSliderChange: (value: number) => void
  spreading: boolean
  firstAlone: boolean
  onShiftToggle?: () => void
}) {
  const { t } = useTranslation()
  const activeLayout: ReaderLayout =
    readerLayout === 'spread' && !canSpread ? 'single' : readerLayout

  const buttonClass =
    'h-6 shrink-0 gap-1 rounded-full px-2.5 text-[11px] font-normal text-foreground/85 hover:bg-foreground/[0.08] hover:text-foreground aria-pressed:bg-primary/20 aria-pressed:font-medium aria-pressed:text-primary'

  return (
    <div
      className={cn(
        'pointer-events-none absolute inset-x-0 bottom-3 z-20 flex justify-center px-3 transition-opacity duration-150',
        barVisible ? 'opacity-100' : 'opacity-0 focus-within:opacity-100',
      )}
    >
      <div
        data-testid='reader-bar'
        data-liquid-glass={barVisible ? 'surface' : undefined}
        onPointerEnter={() => onBarHoverChange(true)}
        onPointerLeave={() => onBarHoverChange(false)}
        className={cn(
          'liquid-glass-surface flex max-w-full flex-wrap items-center justify-center gap-1.5 rounded-full border border-border bg-[var(--surface-floating)]/95 px-3.5 py-1.5 text-[11px] text-foreground shadow-[var(--shadow-floating)] backdrop-blur-md',
          barVisible && 'pointer-events-auto',
        )}
      >
        <span className='shrink-0 font-medium text-foreground tabular-nums'>
          {pageLabel ?? t('reader.noPages')}
        </span>
        {sliderMax > 0 && (
          <div className='w-28 shrink-0 px-1'>
            <Slider
              aria-label={t('reader.jumpToPage')}
              min={0}
              max={sliderMax}
              step={1}
              value={sliderValue}
              className='[&_[data-slot=slider-thumb]]:size-2.5'
              onValueChange={onSliderChange}
            />
          </div>
        )}
        <span className='mx-0.5 h-3.5 w-px shrink-0 bg-border' aria-hidden='true' />
        <Button
          type='button'
          size='sm'
          variant='ghost'
          className={buttonClass}
          aria-pressed={activeLayout === 'continuous'}
          onClick={() => onLayoutChange('continuous')}
        >
          <GalleryVertical className='size-3.5' />
          {t('reader.continuous')}
        </Button>
        <Button
          type='button'
          size='sm'
          variant='ghost'
          className={buttonClass}
          aria-pressed={activeLayout === 'single'}
          onClick={() => onLayoutChange('single')}
        >
          <File className='size-3.5' />
          {t('reader.singlePage')}
        </Button>
        {canSpread && (
          <Button
            type='button'
            size='sm'
            variant='ghost'
            className={buttonClass}
            aria-pressed={activeLayout === 'spread'}
            onClick={() => onLayoutChange('spread')}
          >
            <Columns2 className='size-3.5' />
            {t('reader.spread')}
          </Button>
        )}
        <span className='mx-0.5 h-3.5 w-px shrink-0 bg-border' aria-hidden='true' />
        <Button
          type='button'
          size='sm'
          variant='ghost'
          className={buttonClass}
          aria-pressed={readerFit === 'width'}
          onClick={() => onFitChange(readerFit === 'width' ? 'window' : 'width')}
        >
          {readerFit === 'width' ? (
            <MoveHorizontal className='size-3.5' />
          ) : (
            <Maximize2 className='size-3.5' />
          )}
          {readerFit === 'width' ? t('menu.fitWidth') : t('menu.fit')}
        </Button>
        <Button
          type='button'
          size='sm'
          variant='ghost'
          className={buttonClass}
          aria-pressed={readerBorderless}
          onClick={onBorderlessToggle}
        >
          <Maximize className='size-3.5' />
          {t('reader.borderless')}
        </Button>
        {spreading && onShiftToggle && (
          <Button
            type='button'
            size='sm'
            variant='ghost'
            className={buttonClass}
            aria-pressed={firstAlone}
            onClick={onShiftToggle}
          >
            <BookOpen className='size-3.5' />
            {t('reader.coverAlone')}
          </Button>
        )}
        <Button
          type='button'
          size='sm'
          variant='ghost'
          className={buttonClass}
          aria-pressed={original}
          onClick={onOriginalToggle}
        >
          <Eye className='size-3.5' />
          {t('menu.original')}
        </Button>
        {showDirection && (
          <Button type='button' size='sm' variant='ghost' className={buttonClass} onClick={onFlip}>
            <ArrowLeftRight className='size-3.5' />
            {preferred === 'rtl' ? t('reader.rtl') : t('reader.ltr')}
          </Button>
        )}
      </div>
    </div>
  )
}
