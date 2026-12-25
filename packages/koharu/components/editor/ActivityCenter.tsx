'use client'

import { useMutationState } from '@tanstack/react-query'
import { observeElementRect, useVirtualizer } from '@tanstack/react-virtual'
import type { TFunction } from 'i18next'
import {
  Activity,
  ChevronDown,
  CircleAlert,
  CircleCheck,
  Clock,
  Cpu,
  Download,
  HardDrive,
  Layers,
  LoaderCircle,
  MemoryStick,
  Play,
  Sparkles,
  Square,
  X,
} from 'lucide-react'
import { memo, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'

import { formatBytes } from '@/components/editor/ResourceMonitor'
import { cldrLocales } from '@/lib/i18n'
import { resumePipelineRun, retryPipelineRun, send, usePages } from '@/lib/queries'
import {
  effectiveJobTotal,
  estimateJobEtaMs,
  jobHasHaltedStage,
  pipelineStages,
  resumePlanForJobs,
  retryPlanForJobs,
  useKoharuStore,
  type BatchTelemetry,
  type Job,
  type PageTelemetry,
  type StageRetryStatus,
  type StageTelemetry,
} from '@/lib/store'
import { commands, type Stage, type TokenUsage, type Transfer } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@koharu/ui/components/collapsible'
import { Progress, ProgressLabel, ProgressValue } from '@koharu/ui/components/progress'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { cn } from '@koharu/ui/lib/utils'

/** The bytes from which a download's row says how fast it goes: a model or a runtime package
 * reaches them, and a font or a model's small files, done in a moment, don't. */
const MEASURED = 32e6
/** How long no bytes arrive before the row says it waits for the connection. */
const STALLED = 3000
/** How long the amount done and the time left each stay before the other takes its place. */
const TURN = 6000
/** How near the bottom-right corner, in pixels, the pointer reveals Activity in Read mode. */
const READER_ACTIVITY_BOTTOM_REACH = 96
const READER_ACTIVITY_RIGHT_REACH = 180
/** How many failed page chips show inline before collapsing behind a `+N more` toggle
 * so project-wide failures never stretch Activity over the top command bar. */
const FAILED_PAGES_PREVIEW = 12

type TelemetryTab = 'stages' | 'batches' | 'pages'

/** Shared 1-second clock so StatusBar and ActivityCenter update in the same
 * React commit and CEF frame while a run is active, pausing automatically when
 * the document is hidden/occluded so background windows never wake or repaint. */
const clockListeners = new Set<(now: number) => void>()
let clockTimer: ReturnType<typeof setInterval> | null = null
let visibilityBound = false

function startClockTimer() {
  if (clockTimer !== null || clockListeners.size === 0) return
  if (typeof document !== 'undefined' && document.hidden) return
  clockTimer = setInterval(() => {
    const tick = Date.now()
    for (const notify of clockListeners) notify(tick)
  }, 1000)
}

function stopClockTimer() {
  if (clockTimer !== null) {
    clearInterval(clockTimer)
    clockTimer = null
  }
}

function handleClockVisibilityChange() {
  if (typeof document === 'undefined') return
  if (document.hidden) {
    stopClockTimer()
  } else if (clockListeners.size > 0) {
    const tick = Date.now()
    for (const notify of clockListeners) notify(tick)
    startClockTimer()
  }
}

export function useRunningClock(active: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    setNow(Date.now())
    const listener = (tick: number) => setNow(tick)
    clockListeners.add(listener)
    if (!visibilityBound && typeof document !== 'undefined') {
      visibilityBound = true
      document.addEventListener('visibilitychange', handleClockVisibilityChange)
    }
    startClockTimer()
    return () => {
      clockListeners.delete(listener)
      if (clockListeners.size === 0) {
        stopClockTimer()
        if (visibilityBound && typeof document !== 'undefined') {
          visibilityBound = false
          document.removeEventListener('visibilitychange', handleClockVisibilityChange)
        }
      }
    }
  }, [active])
  return now
}

export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return '0ms'
  if (ms < 1000) return `${Math.round(ms)}ms`
  const secs = ms / 1000
  if (secs < 60) return `${secs.toFixed(1)}s`
  const totalSecs = Math.round(secs)
  const hours = Math.floor(totalSecs / 3600)
  const mins = Math.floor((totalSecs % 3600) / 60)
  const remSecs = totalSecs % 60
  if (hours > 0) return `${hours}h ${mins}m`
  return `${mins}m ${remSecs}s`
}

function formatRetryCountdown(retryAt: number, now: number): string | null {
  const remainingMs = retryAt - now
  if (remainingMs <= 500) return null
  const secs = Math.ceil(remainingMs / 1000)
  if (secs < 60) return `${secs}s`
  const mins = Math.floor(secs / 60)
  const rem = secs % 60
  return rem > 0 ? `${mins}m ${rem}s` : `${mins}m`
}

function formatRetryMessage(retrying: StageRetryStatus, now: number, t: TFunction): string {
  const time = formatRetryCountdown(retrying.retryAt, now)
  if (retrying.status === 429) {
    if (retrying.attempt === 0) {
      return time
        ? t('activity.retryingRateLimitCooldown', { time })
        : t('activity.retryingRateLimitCooldownNow')
    }
    return time
      ? t('activity.retryingRateLimit', { time, attempt: retrying.attempt })
      : t('activity.retryingRateLimitNow', { attempt: retrying.attempt })
  }
  if (retrying.status != null) {
    return time
      ? t('activity.retryingRequestWithStatus', {
          status: retrying.status,
          time,
          attempt: retrying.attempt,
        })
      : t('activity.retryingRequestWithStatusNow', {
          status: retrying.status,
          attempt: retrying.attempt,
        })
  }
  return time
    ? t('activity.retryingRequest', { time, attempt: retrying.attempt })
    : t('activity.retryingRequestNow', { attempt: retrying.attempt })
}

function formatCompactCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return String(n)
}

function hasTokens(tokens: TokenUsage | null | undefined): tokens is TokenUsage {
  return Boolean(tokens && (tokens.input > 0 || tokens.output > 0))
}

function formatPageRange(pageIds: string[], pageNumberById: ReadonlyMap<string, number>): string {
  if (pageNumberById.size === 0 || pageIds.length === 0) return `${pageIds.length}`
  const nums = pageIds
    .map((id) => pageNumberById.get(id) ?? 0)
    .filter((n) => n > 0)
    .sort((a, b) => a - b)
  if (nums.length === 0) return `${pageIds.length}`
  if (nums.length === 1) return `p.${nums[0]}`
  // Collapse contiguous ranges like 1,2,3,4 -> 1-4
  const ranges: string[] = []
  let start = nums[0]
  let end = nums[0]
  for (let i = 1; i < nums.length; i++) {
    if (nums[i] === end + 1) {
      end = nums[i]
    } else {
      ranges.push(start === end ? `${start}` : `${start}–${end}`)
      start = nums[i]
      end = nums[i]
    }
  }
  ranges.push(start === end ? `${start}` : `${start}–${end}`)
  return `p.${ranges.join(', ')}`
}

function jobHasDetails(job: Job): boolean {
  return (
    Object.keys(job.stageStats).length > 0 ||
    job.batches.length > 0 ||
    Object.keys(job.pageStats).length > 0
  )
}

export function ActivityCenter() {
  const { t } = useTranslation()
  const reading = useKoharuStore((state) => state.reading)
  const jobs = useKoharuStore((state) => state.jobs)
  const downloads = useKoharuStore((state) => state.downloads)
  const dismissDownload = useKoharuStore((state) => state.dismissDownload)
  // A chapter's pages still coming; a failure stops it, and its toast says why.
  const loading = useKoharuStore((state) => state.loading)
  const chapter = loading && !loading.error && loading.loaded < loading.total ? loading : null
  const activities = useMutationState({
    filters: { status: 'pending' },
    select: (mutation) => ({ id: mutation.mutationId, label: mutation.meta?.activity }),
  }).flatMap(({ id, label }) => (label ? [{ id, label }] : []))
  const visibleJobs = Object.values(jobs).sort((a, b) => b.id - a.id)
  const runningDownloads = Object.values(downloads).filter(
    (download) => download.state === 'Running',
  )
  const failedDownloads = Object.values(downloads).filter((download) => failure(download) !== null)
  const visibleDownloads = [...runningDownloads, ...failedDownloads]
  const hasItems =
    activities.length > 0 ||
    visibleJobs.length > 0 ||
    visibleDownloads.length > 0 ||
    chapter !== null
  // Collapsed to its title, which then says whether work runs or failed, so it covers less of
  // the canvas and the panel beside it; like other open things it starts open again next time.
  const [open, setOpen] = useState(true)
  // Details start expanded for every job; track only jobs the user explicitly collapsed.
  const [collapsedJobs, setCollapsedJobs] = useState<Record<number, boolean>>({})
  const asideRef = useRef<HTMLElement>(null)
  const pointerFocusRef = useRef(false)
  const [cornerRevealed, setCornerRevealed] = useState(false)
  const [hovered, setHovered] = useState(false)
  const [focused, setFocused] = useState(false)

  useEffect(() => {
    setCornerRevealed(false)
    setHovered(false)
    setFocused(false)
    if (!reading || !hasItems) return

    const handlePointerMove = (event: PointerEvent) => {
      const parentRect = asideRef.current?.offsetParent?.getBoundingClientRect()
      const hasParentRect = Boolean(parentRect && parentRect.width > 0 && parentRect.height > 0)
      const width = hasParentRect ? parentRect!.width : window.innerWidth
      const right = hasParentRect ? parentRect!.right : window.innerWidth
      const bottom = hasParentRect ? parentRect!.bottom : window.innerHeight
      const rightReach = Math.min(
        READER_ACTIVITY_RIGHT_REACH,
        Math.max(96, Math.round(width * 0.25)),
      )
      const dx = right - event.clientX
      const dy = bottom - event.clientY
      setCornerRevealed(dx >= 0 && dx < rightReach && dy >= 0 && dy < READER_ACTIVITY_BOTTOM_REACH)
      if (
        asideRef.current &&
        event.target instanceof Node &&
        !asideRef.current.contains(event.target)
      ) {
        setHovered(false)
      }
    }
    const handleLeave = () => {
      setCornerRevealed(false)
      setHovered(false)
    }
    window.addEventListener('pointermove', handlePointerMove)
    window.addEventListener('blur', handleLeave)
    document.documentElement.addEventListener('pointerleave', handleLeave)
    return () => {
      window.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('blur', handleLeave)
      document.documentElement.removeEventListener('pointerleave', handleLeave)
    }
  }, [reading, hasItems])

  if (!hasItems) return null
  const running =
    activities.length > 0 ||
    chapter !== null ||
    runningDownloads.length > 0 ||
    visibleJobs.some((job) => job.state === 'running')
  const failing =
    failedDownloads.length > 0 ||
    visibleJobs.some((job) => job.state === 'failed' || jobHasHaltedStage(job))
  const activityVisible = !reading || cornerRevealed || hovered || focused

  return (
    <Collapsible
      open={open}
      onOpenChange={setOpen}
      render={<aside ref={asideRef} />}
      aria-label={t('activity.title')}
      data-visible={activityVisible ? 'true' : 'false'}
      data-liquid-glass={activityVisible ? 'surface' : undefined}
      onPointerEnter={() => {
        if (reading && activityVisible) setHovered(true)
      }}
      onPointerMove={() => {
        if (reading && activityVisible) setHovered(true)
      }}
      onPointerLeave={() => setHovered(false)}
      onPointerDownCapture={() => {
        pointerFocusRef.current = true
      }}
      onMouseDownCapture={() => {
        pointerFocusRef.current = true
      }}
      onPointerUpCapture={() => {
        pointerFocusRef.current = false
      }}
      onClickCapture={() => {
        pointerFocusRef.current = false
      }}
      onFocusCapture={() => {
        if (reading && !pointerFocusRef.current) setFocused(true)
      }}
      onBlurCapture={(event) => {
        pointerFocusRef.current = false
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
          setFocused(false)
        }
      }}
      className={cn(
        'liquid-glass-surface absolute right-3 z-30 flex max-w-[calc(100%-1.5rem)] flex-col overflow-hidden rounded-2xl border border-border/60 bg-popover shadow-lg transition-[width,opacity] duration-150',
        reading && open
          ? 'bottom-15 max-h-[min(32rem,calc(100%-7.5rem))]'
          : 'bottom-9 max-h-[min(32rem,calc(100%-5.5rem))]',
        open && 'w-80',
        activityVisible ? 'opacity-100' : 'pointer-events-none opacity-0',
      )}
    >
      <CollapsibleTrigger className='group flex w-full shrink-0 items-center gap-2 rounded-2xl px-3 py-2 outline-none focus-visible:ring-2 focus-visible:ring-ring/40'>
        <span className='text-[10px] font-semibold tracking-[0.1em] uppercase'>
          {t('activity.title')}
        </span>
        {!open && running && (
          <span className='size-1.5 shrink-0 rounded-full bg-primary' aria-hidden='true' />
        )}
        {!open && failing && <CircleAlert className='size-3 text-destructive' aria-hidden='true' />}
        <ChevronDown
          className='ml-auto size-3 rotate-180 text-muted-foreground transition-transform group-data-[panel-open]:rotate-0'
          aria-hidden='true'
        />
      </CollapsibleTrigger>
      {/* Kept mounted while collapsed, so a download's speed keeps its readings. */}
      <CollapsibleContent
        keepMounted
        className='min-h-0 flex-1 overflow-y-auto overscroll-contain border-t'
      >
        {activities.map((activity) => (
          <div
            key={activity.id}
            role='status'
            className='grid grid-cols-[1rem_minmax(0,1fr)] items-center gap-x-2.5 border-b p-3 last:border-b-0'
          >
            <LoaderCircle
              className='size-3.5 animate-spin justify-self-center text-primary motion-reduce:animate-none'
              aria-hidden='true'
            />
            <span className='truncate text-[11px] font-medium'>{t(activity.label)}</span>
          </div>
        ))}
        {chapter && (
          <ProgressRow
            icon={<Download className='mt-0.5 size-3.5 justify-self-center text-primary' />}
            label={t('activity.loadingPages', { loaded: chapter.loaded, total: chapter.total })}
            completed={chapter.loaded}
            total={chapter.total}
          />
        )}
        {runningDownloads.length > 0 && <Downloads downloads={runningDownloads} />}
        {failedDownloads.map((download) => (
          <Failure
            key={download.id}
            message={failure(download) || t('activity.downloadFailed')}
            onDismiss={() => dismissDownload(download.id)}
          />
        ))}
        {visibleJobs.map((job) => (
          <JobItem
            key={job.id}
            job={job}
            expanded={!collapsedJobs[job.id]}
            onToggleExpanded={() =>
              setCollapsedJobs((current) => ({ ...current, [job.id]: !current[job.id] }))
            }
          />
        ))}
      </CollapsibleContent>
    </Collapsible>
  )
}

/** The downloads under way, as one row, so what it measures carries on as files come and go. */
function Downloads({ downloads }: { downloads: Transfer[] }) {
  const { t } = useTranslation()
  const total = downloads.reduce((sum, download) => sum + download.total, 0)
  const completed = downloads.reduce((sum, download) => sum + download.completed, 0)
  const known = downloads.every((download) => download.total > 0)
  return (
    <ProgressRow
      icon={<Download className='mt-0.5 size-3.5 justify-self-center text-primary' />}
      label={
        downloads.length > 1
          ? t('activity.downloadingFiles', { count: downloads.length })
          : downloads[0].name || t('activity.modelDownload')
      }
      completed={known ? completed : null}
      total={total}
      footer={
        Math.max(total, completed) >= MEASURED && (
          <DownloadRate completed={completed} total={known ? total : 0} />
        )
      }
    />
  )
}

/** The line under a download's bar: on the right how fast it goes, and on the left how much is
 * done and how long is left, taking turns. While no bytes arrive it says only that it waits, so a
 * slow download doesn't look like a stuck one. `total` is 0 while the size isn't known. */
function DownloadRate({ completed, total }: { completed: number; total: number }) {
  const { t, i18n } = useTranslation()
  // The speed stays at its last reading while nothing arrives, so the time left fades out whole.
  const [rate, setRate] = useState({ speed: 0, stalled: false, turn: 0 })
  useEffect(() => {
    const start = performance.now()
    let received = 0
    let arrived = start
    // The last three seconds' readings, which the speed is averaged over.
    let samples = [{ at: start, received }]
    // Bytes are counted as each download tells of them, since the row's own sum falls when one
    // finishes, and a finished one is gone from the store with its last bytes.
    const unsubscribe = useKoharuStore.subscribe(({ downloads }, previous) => {
      if (downloads === previous.downloads) return
      let gained = 0
      for (const download of Object.values(downloads)) {
        // A file that starts over is at fewer bytes than before, which isn't an arrival.
        const was = previous.downloads[String(download.id)]?.completed ?? 0
        gained += Math.max(0, download.completed - was)
      }
      for (const [id, was] of Object.entries(previous.downloads)) {
        if (!(id in downloads) && was.state === 'Running')
          gained += Math.max(0, was.total - was.completed)
      }
      if (gained > 0) {
        received += gained
        arrived = performance.now()
      }
    })
    const timer = setInterval(() => {
      const now = performance.now()
      samples = [...samples.slice(-3), { at: now, received }]
      const speed = ((received - samples[0].received) * 1000) / (now - samples[0].at)
      setRate((rate) => ({
        speed: speed > 0 ? speed : rate.speed,
        stalled: now - arrived >= STALLED,
        turn: Math.floor((now - start) / TURN) % 2,
      }))
    }, 1000)
    return () => {
      unsubscribe()
      clearInterval(timer)
    }
  }, [])

  const left = total > completed && rate.speed > 0 ? (total - completed) / rate.speed : null
  const shown = rate.stalled ? null : left !== null && rate.turn === 1 ? 'left' : 'amount'
  const locale = cldrLocales[i18n.language] ?? i18n.language
  const amount = bytes(completed, locale)
  // Hours and minutes, minutes, or under a minute and a half seconds, as the language writes them.
  const minutes = Math.round((left ?? 0) / 60)
  const time =
    left === null
      ? null
      : new Intl.DurationFormat(locale, { style: 'short' }).format(
          minutes >= 60
            ? { hours: Math.floor(minutes / 60), minutes: minutes % 60 }
            : left >= 90
              ? { minutes }
              : { seconds: Math.max(1, Math.round(left)) },
        )
  // One side fades out before the other fades in.
  const side = (visible: boolean) =>
    cn(
      'col-start-1 row-start-1 truncate transition-opacity duration-400 motion-reduce:transition-none',
      visible ? 'opacity-100 delay-400' : 'opacity-0',
    )
  return (
    <div className='mt-1.5 flex gap-2 text-[10px] text-muted-foreground tabular-nums'>
      <div className='grid min-w-0'>
        <span aria-hidden={shown !== 'amount'} className={side(shown === 'amount')}>
          {total > 0
            ? t('activity.downloaded', {
                completed: amount,
                total: bytes(total, locale),
              })
            : amount}
        </span>
        <span aria-hidden={shown !== 'left'} className={side(shown === 'left')}>
          {time !== null && t('activity.timeLeft', { time })}
        </span>
      </div>
      <span className='ml-auto shrink-0'>
        {rate.stalled
          ? t('activity.waitingForConnection')
          : rate.speed > 0 && bytes(rate.speed, locale, '-per-second')}
      </span>
    </div>
  )
}

/** Bytes as `locale` writes them, in the largest decimal unit they fill. */
function bytes(count: number, locale: string, per = ''): string {
  const [unit, scale] =
    count >= 1e9 ? ['gigabyte', 1e9] : count >= 1e6 ? ['megabyte', 1e6] : ['kilobyte', 1e3]
  const digits = scale === 1e3 ? 0 : 1
  return new Intl.NumberFormat(locale, {
    style: 'unit',
    unit: unit + per,
    unitDisplay: 'short',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(count / scale)
}

function JobItem({
  job,
  expanded,
  onToggleExpanded,
}: {
  job: Job
  expanded: boolean
  onToggleExpanded: () => void
}) {
  const { t } = useTranslation()
  const dismiss = useKoharuStore((state) => state.dismissJob)
  const selectPages = useKoharuStore((state) => state.selectPages)
  const selectLayers = useKoharuStore((state) => state.selectLayers)
  const now = useRunningClock(job.state === 'running')

  // Numbered by position in the rail, so the row says where in the run this is.
  const pages = usePages(
    job.page !== null ||
      job.failed.length > 0 ||
      job.pages.length > 0 ||
      Object.keys(job.pageStats).length > 0,
  ).data

  const pageNumberById = useMemo(() => {
    const map = new Map<string, number>()
    if (!pages) return map
    for (let i = 0; i < pages.length; i++) map.set(pages[i].id, i + 1)
    return map
  }, [pages])

  const failedPages = useMemo(
    () =>
      job.failed
        .map((id) => ({ id, number: pageNumberById.get(id) ?? 0 }))
        .filter((entry) => entry.number > 0),
    [job.failed, pageNumberById],
  )

  const jumpTo = useCallback(
    (id: string) => {
      selectPages([id])
      selectLayers([])
      send(commands.show, id, null)
    },
    [selectPages, selectLayers],
  )

  const hasHaltedStage = jobHasHaltedStage(job)
  const retryPlan = useMemo(
    () => retryPlanForJobs([job], new Set(pageNumberById.keys())),
    [job, pageNumberById],
  )
  const resumePlan = useMemo(
    () => resumePlanForJobs([job], new Set(pageNumberById.keys())),
    [job, pageNumberById],
  )
  const canRetry =
    retryPlan.runIds.length > 0 ||
    (job.state === 'failed' && job.failed.length > 0) ||
    (job.state === 'running' && hasHaltedStage)
  const canResume =
    job.state === 'stopped' &&
    (resumePlan.runIds.length > 0 || (job.total > 0 && job.completed < effectiveJobTotal(job)))

  const retryFailed = () => {
    if (!canRetry) return
    retryPipelineRun(job.id)
  }

  const resumeStopped = () => {
    if (!canResume) return
    resumePipelineRun(job.id, { pages: resumePlan.pages, stages: resumePlan.stages })
  }

  const elapsedMs =
    job.state === 'running'
      ? Math.max(0, now - job.startedAt)
      : (job.elapsedMs ?? Math.max(0, (job.endedAt ?? now) - job.startedAt))

  const eta = useMemo(() => estimateJobEtaMs(job, now), [job, now])

  const hasDetails = jobHasDetails(job)

  const retryingStages = useMemo(() => {
    if (job.state !== 'running') return []
    const order = job.stages.length > 0 ? job.stages : pipelineStages
    const entries: { stage: Stage; retrying: StageRetryStatus }[] = []
    for (const stage of order) {
      const retrying = job.stageStats[stage]?.retrying
      if (retrying) entries.push({ stage, retrying })
    }
    return entries
  }, [job.state, job.stages, job.stageStats])

  // Summarize all concurrently executing stages & pages instead of a single overwritten scalar.
  const activeSummary = useMemo(() => {
    const entries = Object.values(job.active)
    if (entries.length === 0) {
      if (!job.page) return ''
      const number = pageNumberById.get(job.page)
      return number ? t('navigator.pageNumber', { number }) : ''
    }
    const grouped = new Map<Stage, string[]>()
    for (const entry of entries) {
      const list = grouped.get(entry.stage) ?? []
      list.push(entry.page)
      grouped.set(entry.stage, list)
    }
    const parts: string[] = []
    for (const stage of pipelineStages) {
      const stagePages = grouped.get(stage)
      if (!stagePages || stagePages.length === 0) continue
      const label = t(`phase.${stage}`, { defaultValue: stage })
      parts.push(`${label} ${formatPageRange(stagePages, pageNumberById)}`)
    }
    return parts.join(' · ')
  }, [job.active, job.page, pageNumberById, t])

  const summaryFooter = (
    <div className='mt-1.5 space-y-1.5'>
      {job.state === 'running' && job.error && (
        <div
          role='alert'
          className='flex items-start gap-1.5 rounded-md border border-destructive/30 bg-destructive/10 px-2 py-1.5 text-[10px] text-destructive'
        >
          <CircleAlert className='mt-0.5 size-3 shrink-0' aria-hidden='true' />
          <p className='max-h-24 min-w-0 flex-1 overflow-y-auto wrap-anywhere'>{job.error}</p>
          {hasHaltedStage && (
            <Button
              size='xs'
              variant='outline'
              className='h-5 shrink-0 px-1.5 text-[10px]'
              onClick={retryFailed}
            >
              {t('activity.retry')}
            </Button>
          )}
        </div>
      )}
      {retryingStages.map(({ stage, retrying }) => (
        <div
          key={stage}
          role='status'
          title={retrying.reason}
          className='flex items-start gap-1.5 rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-1.5 text-[10px] text-amber-700 dark:text-amber-300'
        >
          <LoaderCircle
            className='mt-0.5 size-3 shrink-0 animate-spin motion-reduce:animate-none'
            aria-hidden='true'
          />
          <p className='min-w-0 flex-1 tabular-nums'>{formatRetryMessage(retrying, now, t)}</p>
        </div>
      ))}
      <div className='flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[10px] text-muted-foreground tabular-nums'>
        <span className='inline-flex items-center gap-1'>
          <Clock className='size-2.5 shrink-0' />
          {t('activity.telemetry.elapsed', { time: formatDuration(elapsedMs) })}
        </span>
        {job.state === 'running' && (
          <span className='inline-flex items-center gap-1 text-foreground/80'>
            {eta.overallMs != null
              ? t('activity.telemetry.eta', { time: formatDuration(eta.overallMs) })
              : t('activity.telemetry.etaCalculating')}
          </span>
        )}
        {job.peakRamBytes != null && (
          <span className='inline-flex items-center gap-1' title={t('resources.ram')}>
            <MemoryStick className='size-2.5 shrink-0' />
            {formatBytes(job.peakRamBytes)}
          </span>
        )}
        {job.peakVramBytes != null && job.peakVramBytes > 0 && (
          <span className='inline-flex items-center gap-1' title={t('activity.telemetry.vram')}>
            <HardDrive className='size-2.5 shrink-0' />
            {formatBytes(job.peakVramBytes)}
          </span>
        )}
        {job.avgCpuPercent != null && (
          <span className='inline-flex items-center gap-1' title={t('resources.cpu')}>
            <Cpu className='size-2.5 shrink-0' />
            {Math.round(job.avgCpuPercent)}%
          </span>
        )}
        {hasTokens(job.tokens) && (
          <span className='inline-flex items-center gap-1'>
            <Sparkles className='size-2.5 shrink-0' />
            {t('activity.telemetry.tokensShort', {
              in: formatCompactCount(job.tokens.input),
              out: formatCompactCount(job.tokens.output),
            })}
          </span>
        )}
        {hasDetails && (
          <button
            type='button'
            onClick={onToggleExpanded}
            aria-expanded={expanded}
            className='ml-auto inline-flex items-center gap-0.5 rounded px-1 py-0.5 text-[10px] font-medium text-primary hover:bg-primary/10'
          >
            {t('activity.telemetry.details')}
            <ChevronDown
              className={cn('size-2.5 transition-transform', expanded && 'rotate-180')}
            />
          </button>
        )}
      </div>
      {expanded && hasDetails && (
        <JobTelemetryPanel
          job={job}
          now={now}
          pageNumberById={pageNumberById}
          perStageEtaMs={eta.perStageMs}
          onJumpToPage={jumpTo}
        />
      )}
    </div>
  )

  if (job.state === 'failed') {
    return (
      <div className='border-b last:border-b-0'>
        <Failure
          message={job.error || t('activity.processingFailed')}
          detail={
            <div className='space-y-1.5'>
              <FailedPagesList pages={failedPages} onJumpToPage={jumpTo} />
              {summaryFooter}
            </div>
          }
          onRetry={canRetry ? retryFailed : undefined}
          onDismiss={() => dismiss(String(job.id))}
          noBorder
        />
      </div>
    )
  }

  if (job.state === 'done' || job.state === 'stopped') {
    return (
      <div className='border-b p-3 last:border-b-0'>
        <div className='grid grid-cols-[1rem_minmax(0,1fr)_auto] items-start gap-x-2.5'>
          {job.state === 'done' ? (
            <CircleCheck className='mt-0.5 size-3.5 justify-self-center text-emerald-500' />
          ) : (
            <Square className='mt-1 size-3 justify-self-center text-muted-foreground' />
          )}
          <div className='flex min-w-0 items-center justify-between gap-2'>
            <span className='truncate text-[11px] font-medium'>
              {job.state === 'done'
                ? job.total === 0
                  ? t('activity.alreadyCompleted')
                  : t('activity.completed')
                : t('activity.stopped')}
            </span>
            {job.total > 0 && (
              <span className='shrink-0 text-[10px] text-muted-foreground tabular-nums'>
                {job.completed} / {job.total}
              </span>
            )}
          </div>
          <div className='-mt-1 flex items-center gap-1'>
            {canResume && (
              <Button
                size='xs'
                variant='outline'
                className='h-5 gap-1 px-1.5 text-[10px]'
                onClick={resumeStopped}
              >
                <Play className='size-2.5 fill-current' aria-hidden='true' />
                {t('activity.resume')}
              </Button>
            )}
            <Button
              size='icon-xs'
              variant='ghost'
              aria-label={t('activity.dismiss')}
              onClick={() => dismiss(String(job.id))}
            >
              <X />
            </Button>
          </div>
        </div>
        {summaryFooter}
      </div>
    )
  }

  const activeStages = [...new Set(Object.values(job.active).map((entry) => entry.stage))]
  const currentStage = activeStages.length === 1 ? activeStages[0] : job.stage
  const label =
    activeStages.length > 1
      ? t('activity.processingParallel', { count: activeStages.length })
      : currentStage
        ? t(`phase.${currentStage}`, { defaultValue: currentStage })
        : t('activity.processing')

  return (
    <ProgressRow
      icon={<span className='mt-1.5 size-1.5 justify-self-center rounded-full bg-primary' />}
      label={label}
      detail={activeSummary}
      completed={job.completed}
      total={effectiveJobTotal(job)}
      footer={summaryFooter}
      action={
        <Button
          size='icon-xs'
          variant='ghost'
          className='-mt-1'
          aria-label={t('activity.stop')}
          onClick={() => send(commands.stopPipeline, job.id)}
        >
          <Square className='size-2.5 fill-current' />
        </Button>
      }
    />
  )
}

const TELEMETRY_MAX_H = 'max-h-[min(14rem,max(6rem,calc(100vh-22rem)))]'

function FailedPagesList({
  pages,
  onJumpToPage,
}: {
  pages: { id: string; number: number }[]
  onJumpToPage: (id: string) => void
}) {
  const { t } = useTranslation()
  const [showAll, setShowAll] = useState(false)
  if (pages.length === 0) return null
  const hiddenCount = pages.length - FAILED_PAGES_PREVIEW
  const visible = showAll || hiddenCount <= 0 ? pages : pages.slice(0, FAILED_PAGES_PREVIEW)
  return (
    <div
      data-testid='failed-pages-list'
      className={cn(
        'flex flex-wrap items-center gap-1',
        showAll && 'max-h-24 overflow-y-auto overscroll-contain pr-1',
      )}
    >
      {visible.map(({ id, number }) => (
        <button
          key={id}
          type='button'
          className='rounded bg-foreground/[0.06] px-1.5 py-0.5 text-[9px] text-muted-foreground hover:bg-primary/15 hover:text-foreground'
          onClick={() => onJumpToPage(id)}
        >
          {t('navigator.pageNumber', { number })}
        </button>
      ))}
      {hiddenCount > 0 && (
        <button
          type='button'
          className='rounded bg-primary/10 px-1.5 py-0.5 text-[9px] font-medium text-primary hover:bg-primary/20'
          onClick={() => setShowAll((current) => !current)}
        >
          {showAll
            ? t('activity.showLessPages', { defaultValue: 'Show less' })
            : t('activity.moreFailedPages', {
                count: hiddenCount,
                defaultValue: `+${hiddenCount} more`,
              })}
        </button>
      )}
    </div>
  )
}

function JobTelemetryPanel({
  job,
  now,
  pageNumberById,
  perStageEtaMs,
  onJumpToPage,
}: {
  job: Job
  now: number
  pageNumberById: ReadonlyMap<string, number>
  perStageEtaMs: Partial<Record<Stage, number>>
  onJumpToPage: (id: string) => void
}) {
  const { t } = useTranslation()
  const [tab, setTab] = useState<TelemetryTab>('stages')

  const stageEntries = useMemo(() => {
    const order = job.stages.length > 0 ? job.stages : pipelineStages
    const list: { stage: Stage; stat: StageTelemetry }[] = []
    for (const stage of order) {
      const stat = job.stageStats[stage]
      if (stat) list.push({ stage, stat })
    }
    return list
  }, [job.stages, job.stageStats])

  const pageCount = useMemo(() => {
    const ids = job.pages.length > 0 ? job.pages : Object.keys(job.pageStats)
    let count = 0
    for (const id of ids) {
      if (job.pageStats[id]) count += 1
    }
    return count
  }, [job.pages, job.pageStats])

  return (
    <div className='rounded-lg border border-border/60 bg-muted/35 p-2'>
      <div className='mb-2 flex items-center gap-1'>
        <TabPill active={tab === 'stages'} onClick={() => setTab('stages')}>
          <Activity className='size-2.5' />
          {t('activity.telemetry.stages')} ({stageEntries.length})
        </TabPill>
        <TabPill active={tab === 'batches'} onClick={() => setTab('batches')}>
          <Layers className='size-2.5' />
          {t('activity.telemetry.batches')} ({job.batches.length})
        </TabPill>
        <TabPill active={tab === 'pages'} onClick={() => setTab('pages')}>
          {t('activity.telemetry.pages')} ({pageCount})
        </TabPill>
      </div>

      {tab === 'stages' && (
        <ScrollArea
          className={cn(TELEMETRY_MAX_H, 'min-w-0 overflow-hidden')}
          viewportClassName={cn(TELEMETRY_MAX_H, 'overscroll-contain pr-2.5')}
        >
          <div className='space-y-1.5'>
            {stageEntries.map(({ stage, stat }) => {
              const effectiveTotal = Math.max(0, stat.total - stat.skipped)
              const completedPct =
                effectiveTotal > 0
                  ? Math.min(100, (stat.completed / effectiveTotal) * 100)
                  : stat.skipped > 0 && stat.failed === 0
                    ? 100
                    : 0
              const failedPct =
                effectiveTotal > 0
                  ? Math.min(100 - completedPct, (stat.failed / effectiveTotal) * 100)
                  : 0
              const avgMs =
                stat.completed > 0 && stat.elapsedMs > 0 ? stat.elapsedMs / stat.completed : null
              const stageEta = perStageEtaMs[stage]
              return (
                <div
                  key={stage}
                  className='rounded-md border border-border/50 bg-background/60 px-2 py-1.5 text-[10px]'
                >
                  <div className='flex items-center justify-between gap-2'>
                    <span className='flex items-center gap-1.5 font-medium text-foreground'>
                      {stat.active > 0 && job.state === 'running' && (
                        <span className='size-1.5 rounded-full bg-primary' />
                      )}
                      {t(`phase.${stage}`, { defaultValue: stage })}
                      {stat.halted && (
                        <span className='rounded bg-destructive/15 px-1.5 py-0.5 text-[9px] font-normal text-destructive'>
                          {t('activity.telemetry.batchState.failed')}
                        </span>
                      )}
                      {!stat.halted && stat.retrying && job.state === 'running' && (
                        <span
                          title={stat.retrying.reason}
                          className='rounded bg-amber-500/15 px-1.5 py-0.5 text-[9px] font-normal text-amber-600 tabular-nums dark:text-amber-400'
                        >
                          {stat.retrying.status === 429
                            ? t('activity.telemetry.batchState.rateLimited')
                            : t('activity.telemetry.batchState.retrying')}
                          {(() => {
                            const left = formatRetryCountdown(stat.retrying.retryAt, now)
                            return left ? ` · ${left}` : ''
                          })()}
                        </span>
                      )}
                    </span>
                    <span className='text-muted-foreground tabular-nums'>
                      {stat.completed}/{effectiveTotal}
                      {stat.failed > 0 && (
                        <span className='ml-1 text-destructive'>({stat.failed})</span>
                      )}
                    </span>
                  </div>
                  <div className='mt-1 flex h-1 w-full overflow-hidden rounded-full bg-foreground/10'>
                    {completedPct > 0 && (
                      <div
                        className={cn(
                          'h-full transition-[width] duration-200',
                          effectiveTotal === 0 ? 'bg-muted-foreground/40' : 'bg-primary/80',
                        )}
                        style={{ width: `${completedPct}%` }}
                      />
                    )}
                    {failedPct > 0 && (
                      <div
                        className='h-full bg-destructive/80 transition-[width] duration-200'
                        style={{ width: `${failedPct}%` }}
                      />
                    )}
                  </div>
                  <div className='mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[9px] text-muted-foreground tabular-nums'>
                    <span>{formatDuration(stat.elapsedMs)}</span>
                    {stat.skipped > 0 && (
                      <span>{t('activity.telemetry.skipped', { count: stat.skipped })}</span>
                    )}
                    {avgMs != null && (
                      <span>
                        {t('activity.telemetry.avgPerPage', { time: formatDuration(avgMs) })}
                      </span>
                    )}
                    {job.state === 'running' && stageEta != null && stageEta > 0 && (
                      <span className='text-foreground/80'>
                        {t('activity.telemetry.eta', { time: formatDuration(stageEta) })}
                      </span>
                    )}
                    {stat.avgCpuPercent != null && (
                      <span>CPU {Math.round(stat.avgCpuPercent)}%</span>
                    )}
                    {stat.peakRamBytes != null && <span>RAM {formatBytes(stat.peakRamBytes)}</span>}
                    {stat.peakVramBytes != null && stat.peakVramBytes > 0 && (
                      <span>VRAM {formatBytes(stat.peakVramBytes)}</span>
                    )}
                    {hasTokens(stat.tokens) && (
                      <span>
                        {t('activity.telemetry.tokensShort', {
                          in: formatCompactCount(stat.tokens.input),
                          out: formatCompactCount(stat.tokens.output),
                        })}
                      </span>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        </ScrollArea>
      )}

      {tab === 'batches' && <BatchesList batches={job.batches} pageNumberById={pageNumberById} />}

      {tab === 'pages' && (
        <PagesList
          pageIds={job.pages}
          pageStats={job.pageStats}
          pageNumberById={pageNumberById}
          onJumpToPage={onJumpToPage}
        />
      )}
    </div>
  )
}

const BatchesList = memo(function BatchesList({
  batches,
  pageNumberById,
}: {
  batches: BatchTelemetry[]
  pageNumberById: ReadonlyMap<string, number>
}) {
  const { t } = useTranslation()
  const viewportRef = useRef<HTMLDivElement>(null)
  const virtualizer = useVirtualizer({
    count: batches.length,
    getScrollElement: () => viewportRef.current,
    getItemKey: (index) => batches[index]?.batchId ?? index,
    estimateSize: () => 68,
    overscan: 6,
    initialRect: { width: 380, height: 280 },
    observeElementRect: (instance, callback) =>
      observeElementRect(instance, (rect) =>
        callback({ width: rect.width || 380, height: rect.height || 280 }),
      ),
  })

  if (batches.length === 0) {
    return (
      <p className='py-4 text-center text-[10px] text-muted-foreground'>
        {t('activity.telemetry.noBatches')}
      </p>
    )
  }

  return (
    <ScrollArea
      className={cn(TELEMETRY_MAX_H, 'min-w-0 overflow-hidden')}
      viewportClassName={cn(TELEMETRY_MAX_H, 'overscroll-contain pr-2.5')}
      viewportRef={viewportRef}
    >
      <div className='relative w-full' style={{ height: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map((virtualRow) => {
          const batch = batches[virtualRow.index]
          if (!batch) return null
          return (
            <div
              key={virtualRow.key}
              data-index={virtualRow.index}
              ref={virtualizer.measureElement}
              className='absolute top-0 left-0 w-full pb-1.5 last:pb-0'
              style={{ transform: `translateY(${virtualRow.start}px)` }}
            >
              <BatchRow batch={batch} pageNumberById={pageNumberById} />
            </div>
          )
        })}
      </div>
    </ScrollArea>
  )
})

const PagesList = memo(function PagesList({
  pageIds,
  pageStats,
  pageNumberById,
  onJumpToPage,
}: {
  pageIds: string[]
  pageStats: Record<string, PageTelemetry>
  pageNumberById: ReadonlyMap<string, number>
  onJumpToPage: (id: string) => void
}) {
  const { t } = useTranslation()
  const viewportRef = useRef<HTMLDivElement>(null)
  const pageEntries = useMemo(() => {
    const ids = pageIds.length > 0 ? pageIds : Object.keys(pageStats)
    const list: { id: string; number: number; stat: PageTelemetry }[] = []
    for (const id of ids) {
      const stat = pageStats[id]
      if (!stat) continue
      list.push({ id, number: pageNumberById.get(id) ?? list.length + 1, stat })
    }
    return list
  }, [pageIds, pageStats, pageNumberById])

  const virtualizer = useVirtualizer({
    count: pageEntries.length,
    getScrollElement: () => viewportRef.current,
    getItemKey: (index) => pageEntries[index]?.id ?? index,
    estimateSize: () => 64,
    overscan: 6,
    initialRect: { width: 380, height: 280 },
    observeElementRect: (instance, callback) =>
      observeElementRect(instance, (rect) =>
        callback({ width: rect.width || 380, height: rect.height || 280 }),
      ),
  })

  return (
    <ScrollArea
      className={cn(TELEMETRY_MAX_H, 'min-w-0 overflow-hidden')}
      viewportClassName={cn(TELEMETRY_MAX_H, 'overscroll-contain pr-2.5')}
      viewportRef={viewportRef}
    >
      <div className='relative w-full' style={{ height: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map((virtualRow) => {
          const entry = pageEntries[virtualRow.index]
          if (!entry) return null
          const { id, number, stat } = entry
          return (
            <div
              key={virtualRow.key}
              data-index={virtualRow.index}
              ref={virtualizer.measureElement}
              className='absolute top-0 left-0 w-full pb-1 last:pb-0'
              style={{ transform: `translateY(${virtualRow.start}px)` }}
            >
              <button
                type='button'
                onClick={() => onJumpToPage(id)}
                className='w-full rounded-md border border-border/50 bg-background/60 px-2 py-1.5 text-left text-[10px] transition-colors hover:border-primary/40 hover:bg-primary/[0.04]'
              >
                <div className='flex items-center justify-between gap-2'>
                  <span className='font-medium text-foreground'>
                    {t('navigator.pageNumber', { number })}
                  </span>
                  <div className='flex flex-wrap items-center justify-end gap-x-2 gap-y-0.5 text-[9px] text-muted-foreground tabular-nums'>
                    {stat.elapsedMs > 0 && <span>{formatDuration(stat.elapsedMs)}</span>}
                    {stat.peakRamBytes != null && <span>{formatBytes(stat.peakRamBytes)}</span>}
                    {stat.peakVramBytes != null && stat.peakVramBytes > 0 && (
                      <span>VRAM {formatBytes(stat.peakVramBytes)}</span>
                    )}
                    {hasTokens(stat.tokens) && (
                      <span>
                        {t('activity.telemetry.tokensShort', {
                          in: formatCompactCount(stat.tokens.input),
                          out: formatCompactCount(stat.tokens.output),
                        })}
                      </span>
                    )}
                  </div>
                </div>
                <div className='mt-1 flex flex-wrap gap-1'>
                  {pipelineStages.map((stage) => {
                    const step = stat.stages[stage]
                    if (!step) return null
                    return (
                      <span
                        key={stage}
                        title={step.error ?? undefined}
                        className={cn(
                          'inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[9px] tabular-nums',
                          step.state === 'failed'
                            ? 'bg-destructive/15 text-destructive'
                            : step.state === 'running'
                              ? 'bg-primary/15 text-primary'
                              : step.state === 'skipped'
                                ? 'bg-muted/60 text-muted-foreground/75'
                                : 'bg-muted text-muted-foreground',
                        )}
                      >
                        {step.state === 'running' && (
                          <span className='size-1.5 shrink-0 rounded-full bg-primary' />
                        )}
                        {t(`phase.${stage}`, { defaultValue: stage })}
                        {step.state === 'skipped'
                          ? ` ${t('activity.telemetry.skippedShort')}`
                          : step.state !== 'running' && ` ${formatDuration(step.elapsedMs)}`}
                      </span>
                    )
                  })}
                </div>
              </button>
            </div>
          )
        })}
      </div>
    </ScrollArea>
  )
})

function BatchRow({
  batch,
  pageNumberById,
}: {
  batch: BatchTelemetry
  pageNumberById: ReadonlyMap<string, number>
}) {
  const { t } = useTranslation()
  return (
    <div className='rounded-md border border-border/50 bg-background/60 px-2 py-1.5 text-[10px]'>
      <div className='flex items-center justify-between gap-2'>
        <div className='flex min-w-0 flex-wrap items-center gap-x-1.5 gap-y-0.5'>
          <span className='font-medium text-foreground'>
            {t(`phase.${batch.stage}`, { defaultValue: batch.stage })}
          </span>
          <span className='text-muted-foreground tabular-nums'>
            {formatPageRange(batch.pages, pageNumberById)}
          </span>
        </div>
        <span
          className={cn(
            'shrink-0 rounded px-1.5 py-0.5 text-[9px]',
            batch.state === 'running'
              ? 'bg-primary/15 text-primary'
              : batch.state === 'split'
                ? 'bg-amber-500/15 text-amber-600 dark:text-amber-400'
                : batch.state === 'failed'
                  ? 'bg-destructive/15 text-destructive'
                  : 'bg-muted text-muted-foreground',
          )}
        >
          {t(`activity.telemetry.batchState.${batch.state}`)}
        </span>
      </div>
      {batch.model && (
        <p className='mt-0.5 font-mono text-[9px] break-all text-muted-foreground'>{batch.model}</p>
      )}
      <div className='mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[9px] text-muted-foreground tabular-nums'>
        {batch.elapsedMs > 0 && <span>{formatDuration(batch.elapsedMs)}</span>}
        {batch.queueWaitMs > 50 && (
          <span>
            {t('activity.telemetry.queueWait', { time: formatDuration(batch.queueWaitMs) })}
          </span>
        )}
        {hasTokens(batch.tokens) && (
          <span>
            {t('activity.telemetry.tokensShort', {
              in: formatCompactCount(batch.tokens.input),
              out: formatCompactCount(batch.tokens.output),
            })}
            {batch.tokens.cached > 0 &&
              ` · ${t('activity.telemetry.cached', { count: formatCompactCount(batch.tokens.cached) })}`}
          </span>
        )}
        {batch.resources?.ram_bytes != null && (
          <span>RAM {formatBytes(batch.resources.ram_bytes)}</span>
        )}
        {batch.resources?.vram_bytes != null && batch.resources.vram_bytes > 0 && (
          <span>VRAM {formatBytes(batch.resources.vram_bytes)}</span>
        )}
      </div>
    </div>
  )
}

function TabPill({
  active,
  onClick,
  children,
}: {
  active: boolean
  onClick: () => void
  children: ReactNode
}) {
  return (
    <button
      type='button'
      onClick={onClick}
      className={cn(
        'inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[10px] font-medium transition-colors',
        active
          ? 'bg-background text-foreground shadow-xs'
          : 'text-muted-foreground hover:text-foreground',
      )}
    >
      {children}
    </button>
  )
}

/** A row of work under way: its name and how far along it is, in the interface's language, over
 * its bar, which runs on its own while the total is unknown. */
function ProgressRow({
  icon,
  label,
  detail,
  completed,
  total,
  action,
  footer,
}: {
  icon: ReactNode
  label: string
  /** Where the work is, under its name. */
  detail?: string
  completed: number | null
  total: number
  action?: ReactNode
  /** Under the bar. */
  footer?: ReactNode
}) {
  const { i18n } = useTranslation()
  return (
    <div className='border-b p-3 last:border-b-0'>
      <div className='grid grid-cols-[1rem_minmax(0,1fr)_1.5rem] items-start gap-x-2.5'>
        {icon}
        <div className='min-w-0'>
          <Progress
            value={completed !== null && total > 0 ? Math.min(completed, total) : null}
            max={total || 100}
            locale={i18n.language}
            className='min-w-0 gap-x-2 gap-y-1.5'
          >
            <ProgressLabel className='min-w-0 flex-1 truncate text-[11px] font-medium'>
              {label}
            </ProgressLabel>
            <ProgressValue className='text-[10px] text-foreground' />
            {detail && (
              <p className='w-full text-[10px] leading-snug break-words text-muted-foreground'>
                {detail}
              </p>
            )}
          </Progress>
        </div>
        {action ?? <span aria-hidden='true' />}
      </div>
      {footer && <div className='min-w-0'>{footer}</div>}
    </div>
  )
}

/** A failure's row: why, and under it where, as a running row names its page. Its message copies
 * for a report from a button before the dismiss one, as an error's toast places its action. */
function Failure({
  message,
  detail,
  onRetry,
  onDismiss,
  noBorder = false,
}: {
  message: string
  detail?: ReactNode
  onRetry?: () => void
  onDismiss: () => void
  noBorder?: boolean
}) {
  const { t } = useTranslation()
  const [copied, setCopied] = useState(false)
  return (
    <div className={cn('p-3 text-[11px]', !noBorder && 'border-b last:border-b-0')}>
      <div className='grid grid-cols-[1rem_minmax(0,1fr)_1.5rem] items-start gap-x-2.5'>
        <CircleAlert className='mt-0.5 size-3.5 justify-self-center text-destructive' />
        <div className='min-w-0'>
          <p className='max-h-28 overflow-y-auto leading-snug wrap-anywhere text-destructive'>
            {message}
          </p>
          {typeof detail === 'string' && (
            <p className='mt-0.5 truncate text-[10px] text-muted-foreground'>{detail}</p>
          )}
          <div className='mt-2 flex flex-wrap items-center gap-1.5'>
            {onRetry && (
              <Button size='xs' variant='outline' onClick={onRetry}>
                {t('activity.retry')}
              </Button>
            )}
            <Button
              size='xs'
              variant='outline'
              onClick={() =>
                void navigator.clipboard.writeText(message).then(() => setCopied(true))
              }
            >
              {t(copied ? 'common.copied' : 'common.copy')}
            </Button>
          </div>
        </div>
        <Button
          size='icon-xs'
          variant='ghost'
          className='-mt-1'
          aria-label={t('activity.dismiss')}
          onClick={onDismiss}
        >
          <X />
        </Button>
      </div>
      {typeof detail !== 'string' && detail && <div className='mt-2 min-w-0'>{detail}</div>}
    </div>
  )
}

/** Why a download failed, or `null` while it hasn't. */
function failure(download: Transfer): string | null {
  return typeof download.state === 'object' ? download.state.Failed : null
}
