'use client'

import { ArrowLeftRight, BookOpen, Columns2, Eye, File } from 'lucide-react'
import {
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
import { send, useProject } from '@/lib/queries'
import { pressesSpace, useShortcut } from '@/lib/shortcuts'
import { useKoharuStore } from '@/lib/store'
import { commands, type FacingPage, type PageId, type PageSide } from '@koharu/ipc/protocol'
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

/** The reader: the open project's pages fit to the window, optionally two at a time on wide
 * windows, with Original (\) peek and a page scrubber slider. */
export function Reader() {
  const { t } = useTranslation()
  const surface = useRef<HTMLDivElement>(null)
  useCanvasViewport(surface)
  const project = useProject().data
  const pages = project?.pages ?? []
  const index = pages.findIndex((page) => page.id === project?.page)
  const reading = useGallery((state) => (project ? state.readings[project.name] : undefined))
  const [preferred, setPreferred] = useState<Turning>(storedDirection)
  const readerSpread = useKoharuStore((state) => state.readerSpread)
  const setReaderSpread = useKoharuStore((state) => state.setReaderSpread)
  const [original, setOriginal] = useState(false)
  useEffect(() => {
    send(commands.setOriginal, original)
    return () => send(commands.setOriginal, false)
  }, [original])

  // A chapter's own direction wins; a webtoon's strip turns forward downward and to the right.
  const direction: Turning =
    reading?.direction === 'rtl' ? 'rtl' : reading?.direction ? 'ltr' : preferred
  // What a click on the left half and on the right half turns by.
  const [left, right] = direction === 'rtl' ? [1, -1] : [-1, 1]

  const [wide, setWide] = useState(false)
  useLayoutEffect(() => {
    const element = surface.current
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
  const canSpread = wide && reading?.direction !== 'vertical'
  const spreading = canSpread && readerSpread
  const [shifted, setShifted] = useState(false)
  const firstAlone = standsAlone(reading?.firstPage, direction) !== shifted
  const spreadsShown = spreading
    ? spreads(pages.length, firstAlone)
    : pages.map((_, page) => [page])
  const at = spreadsShown.findIndex((spread) => spread.includes(index))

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
  const spread = spreadsShown[at]
  const wanted = spread && facing(spread)
  const wantedKey = wanted ? `${wanted.page}:${wanted.side}` : null
  const first = spread && pages[spread[0]]?.id
  useEffect(() => {
    if (!project?.page || !first) return
    const shownFacing = sent.current?.page === project.page ? sent.current.facing : null
    if (first === project.page && wantedKey === shownFacing) return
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
    if (project?.page) send(commands.fit)
  }, [project?.page])

  const forwardKey = direction === 'rtl' ? 'arrowleft' : 'arrowright'
  const backwardKey = direction === 'rtl' ? 'arrowright' : 'arrowleft'
  useHotkeys([forwardKey, 'arrowdown', 'pagedown'], () => turn(1), { preventDefault: true })
  useHotkeys('space', () => turn(1), { preventDefault: true, ignoreEventWhen: pressesSpace })
  useHotkeys([backwardKey, 'arrowup', 'pageup'], () => turn(-1), { preventDefault: true })
  useHotkeys('home', () => show(spreadsShown[0]), { preventDefault: true })
  useHotkeys('end', () => show(spreadsShown.at(-1)), { preventDefault: true })
  useShortcut('original', () => setOriginal((current) => !current), { preventDefault: true })

  // One turn for each wheel gesture, not each of its events.
  const wheeling = useRef(0)
  const wheel = (event: WheelEvent) => {
    const now = performance.now()
    if (now - wheeling.current < 250 || Math.abs(event.deltaY) < 4) return
    wheeling.current = now
    turn(event.deltaY > 0 ? 1 : -1)
  }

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
  const point = (event: PointerEvent) => {
    const bottom = event.currentTarget.getBoundingClientRect().bottom
    setIndicating(bottom - event.clientY < indicatorReach)
  }

  return (
    <div
      className='relative h-full min-h-0 bg-transparent'
      onPointerMove={point}
      onPointerLeave={() => setIndicating(false)}
    >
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
      <div
        className={cn(
          'pointer-events-none absolute inset-x-0 bottom-3 flex justify-center transition-opacity duration-150',
          indicating ? 'opacity-100' : 'opacity-0 focus-within:opacity-100',
        )}
      >
        <div
          className={cn(
            'flex items-center gap-2 rounded-full border border-border/60 bg-[var(--surface-panel)]/90 px-3 py-1 text-[10px] text-muted-foreground shadow-sm backdrop-blur',
            indicating && 'pointer-events-auto',
          )}
        >
          <span className='shrink-0 tabular-nums'>
            {pages.length === 0
              ? t('reader.noPages')
              : `${spread && spread.length > 1 ? `${spread[0] + 1}–${spread[1] + 1}` : index + 1} / ${pages.length}`}
          </span>
          {spreadsShown.length > 1 && at >= 0 && (
            <Slider
              aria-label={t('reader.jumpToPage')}
              min={0}
              max={spreadsShown.length - 1}
              step={1}
              value={at}
              className='w-28 shrink-0 [&_[data-slot=slider-thumb]]:size-2.5'
              onValueChange={(value) => show(spreadsShown[value])}
            />
          )}
          {canSpread && (
            <Button
              size='sm'
              variant='ghost'
              className='h-6 gap-1 px-2 text-[10px] aria-pressed:bg-foreground/[0.07] aria-pressed:text-foreground'
              aria-pressed={readerSpread}
              onClick={() => setReaderSpread(!readerSpread)}
            >
              {readerSpread ? <Columns2 className='size-3' /> : <File className='size-3' />}
              {readerSpread ? t('reader.spread') : t('reader.singlePage')}
            </Button>
          )}
          {spreading && (
            <Button
              size='sm'
              variant='ghost'
              className='h-6 gap-1 px-2 text-[10px] aria-pressed:bg-foreground/[0.07] aria-pressed:text-foreground'
              aria-pressed={firstAlone}
              onClick={() => setShifted(!shifted)}
            >
              <BookOpen className='size-3' />
              {t('reader.coverAlone')}
            </Button>
          )}
          <Button
            size='sm'
            variant='ghost'
            className='h-6 gap-1 px-2 text-[10px] aria-pressed:bg-foreground/[0.07] aria-pressed:text-foreground'
            aria-pressed={original}
            onClick={() => setOriginal(!original)}
          >
            <Eye className='size-3' />
            {t('menu.original')}
          </Button>
          {!reading?.direction && (
            <Button size='sm' variant='ghost' className='h-6 gap-1 px-2 text-[10px]' onClick={flip}>
              <ArrowLeftRight className='size-3' />
              {preferred === 'rtl' ? t('reader.rtl') : t('reader.ltr')}
            </Button>
          )}
        </div>
      </div>
    </div>
  )
}
