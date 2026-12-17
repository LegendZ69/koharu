'use client'

import { Check, ChevronDown, LoaderCircle } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { formatDuration } from '@/components/editor/ActivityCenter'
import { send, usePage, useProject } from '@/lib/queries'
import { effectiveJobTotal, estimateJobEtaMs, useKoharuStore } from '@/lib/store'
import { commands } from '@koharu/ipc/protocol'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@koharu/ui/components/dropdown-menu'
import { Slider } from '@koharu/ui/components/slider'

const quickZooms = [0.25, 0.5, 0.75, 1.5, 2, 4] as const

interface StatusBarProps {
  onZoomChange: (zoom: number) => void
}

export function StatusBar({ onZoomChange }: StatusBarProps) {
  const { t } = useTranslation()
  const project = useProject().data
  const page = usePage().data
  // Selects the displayed percentage so translation-only camera changes do not re-render the bar.
  const zoom = useKoharuStore((state) => state.camera && Math.round(state.camera.zoom * 100))
  const fitWidth = useKoharuStore((state) => Boolean(state.camera?.fit_width))
  const activeJob = useKoharuStore(
    (state) => Object.values(state.jobs).find((job) => job.state === 'running') ?? null,
  )
  const activeJobId = activeJob?.id ?? null
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => {
    if (activeJobId === null) return
    setNow(Date.now())
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [activeJobId])

  const pages = project?.pages
  const { totalTexts, translatedTexts } = useMemo(() => {
    let total = 0
    let translated = 0
    for (const item of pages ?? []) {
      total += item.texts
      translated += item.translated
    }
    return { totalTexts: total, translatedTexts: translated }
  }, [pages])
  const activeEta = activeJob ? estimateJobEtaMs(activeJob, now).overallMs : null
  const activeElapsed = activeJob ? Math.max(0, now - activeJob.startedAt) : 0

  return (
    <footer className='flex h-7 shrink-0 items-center gap-3 overflow-hidden border-t border-border/80 bg-[var(--surface-toolbar)] px-2.5 text-[10px] text-muted-foreground'>
      <div className='flex shrink-0 items-center gap-2'>
        {zoom !== null && (
          <>
            <Slider
              aria-label={t('status.zoom')}
              min={10}
              max={800}
              step={5}
              value={Math.min(800, Math.max(10, zoom))}
              className='w-24 shrink-0 [&_[data-slot=slider-thumb]]:size-2'
              onValueChange={(value) => onZoomChange(value / 100)}
            />
            <DropdownMenu>
              <DropdownMenuTrigger
                type='button'
                aria-label={t('status.zoomPresets')}
                className='flex h-5 items-center gap-0.5 rounded px-1 text-right text-foreground tabular-nums transition-colors outline-none hover:bg-foreground/[0.06] focus-visible:ring-2 focus-visible:ring-ring/40'
              >
                <span className='min-w-[2.25rem] text-right'>{zoom}%</span>
                <ChevronDown className='size-2.5 text-muted-foreground' aria-hidden='true' />
              </DropdownMenuTrigger>
              <DropdownMenuContent align='start' side='top' className='w-36'>
                <DropdownMenuItem onClick={() => send(commands.fit)}>
                  {t('menu.fit')}
                </DropdownMenuItem>
                <DropdownMenuItem onClick={() => send(commands.fitWidth)}>
                  <span className='flex-1'>{t('menu.fitWidth')}</span>
                  {fitWidth && <Check className='size-3 text-primary' aria-hidden='true' />}
                </DropdownMenuItem>
                <DropdownMenuItem onClick={() => onZoomChange(1)}>
                  {t('menu.actualSize')}
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                {quickZooms.map((preset) => (
                  <DropdownMenuItem key={preset} onClick={() => onZoomChange(preset)}>
                    <span className='tabular-nums'>{Math.round(preset * 100)}%</span>
                  </DropdownMenuItem>
                ))}
              </DropdownMenuContent>
            </DropdownMenu>
          </>
        )}
      </div>
      <div className='flex-1' />
      {activeJob && (
        <span className='inline-flex shrink-0 items-center gap-1.5 rounded-full bg-primary/10 px-2 py-0.5 text-[10px] font-medium whitespace-nowrap text-primary tabular-nums'>
          <LoaderCircle className='size-2.5 shrink-0 animate-spin' aria-hidden='true' />
          <span>
            {activeJob.completed}/{effectiveJobTotal(activeJob)}
          </span>
          <span className='text-primary/70'>·</span>
          <span>{formatDuration(activeElapsed)}</span>
          {activeEta != null && (
            <>
              <span className='text-primary/70'>·</span>
              <span>{t('activity.telemetry.eta', { time: formatDuration(activeEta) })}</span>
            </>
          )}
        </span>
      )}
      {totalTexts > 0 && (
        <span
          className='shrink-0 whitespace-nowrap tabular-nums'
          title={t('navigator.translated', { translated: translatedTexts, total: totalTexts })}
        >
          {t('status.translatedTotal', {
            translated: translatedTexts,
            total: totalTexts,
            percent: Math.round((translatedTexts / totalTexts) * 100),
          })}
        </span>
      )}
      {page && (
        <span className='shrink-0 whitespace-nowrap tabular-nums'>
          {page.size.width} × {page.size.height} px
        </span>
      )}
    </footer>
  )
}
