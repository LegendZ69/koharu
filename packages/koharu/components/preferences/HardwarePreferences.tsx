'use client'

import { openUrl } from '@tauri-apps/plugin-opener'
import {
  Check,
  CircleAlert,
  Cpu,
  ExternalLink,
  Flame,
  Gauge,
  Gpu as GpuIcon,
  LoaderCircle,
  RefreshCw,
  Sparkles,
  ThermometerSnowflake,
  TriangleAlert,
  Zap,
  type LucideIcon,
} from 'lucide-react'
import { useTranslation } from 'react-i18next'

import { BackendBadge } from '@/components/controls/BackendBadge'
import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
} from '@/components/preferences/PreferenceFields'
import { describeMemory, describeProblem, hasUsableGpu, isSelectableGpu } from '@/lib/hardware'
import { useHardware, useHardwareCapabilities } from '@/lib/queries'
import type { Gpu, HardwareConfig, Status } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import { Switch } from '@koharu/ui/components/switch'
import { cn } from '@koharu/ui/lib/utils'

/** Each status's icon and its tile's tint. */
const tiles: Record<Status['kind'], [LucideIcon, string]> = {
  running: [GpuIcon, 'bg-muted text-foreground'],
  usable: [GpuIcon, 'bg-muted text-muted-foreground'],
  failed: [CircleAlert, 'bg-destructive/10 text-destructive'],
  unusable: [TriangleAlert, 'bg-yellow-500/15 text-yellow-600 dark:text-yellow-400'],
}

export type HardwarePresetId = 'cool' | 'balanced' | 'performance' | 'max'

export const DEFAULT_HARDWARE_CONFIG: HardwareConfig = {
  device: null,
  rayon_threads: null,
  tokio_worker_threads: null,
  tokio_max_blocking_threads: null,
  torch_threads: null,
  llm_threads: null,
  max_in_flight_pages: null,
  model_keep_alive_secs: null,
  flush_gpu_cache_after_stage: false,
  parallel_stages: false,
  cudnn_enabled: null,
  cudnn_benchmark: false,
}

function normalized(value?: HardwareConfig): Required<HardwareConfig> {
  return {
    device: value?.device ?? null,
    rayon_threads: value?.rayon_threads ?? null,
    tokio_worker_threads: value?.tokio_worker_threads ?? null,
    tokio_max_blocking_threads: value?.tokio_max_blocking_threads ?? null,
    torch_threads: value?.torch_threads ?? null,
    llm_threads: value?.llm_threads ?? null,
    max_in_flight_pages: value?.max_in_flight_pages ?? null,
    model_keep_alive_secs: value?.model_keep_alive_secs ?? null,
    flush_gpu_cache_after_stage: value?.flush_gpu_cache_after_stage ?? false,
    parallel_stages: value?.parallel_stages ?? false,
    cudnn_enabled: value?.cudnn_enabled ?? null,
    cudnn_benchmark: value?.cudnn_benchmark ?? false,
  }
}

function matchesPreset(current: Required<HardwareConfig>, preset: HardwareConfig): boolean {
  return (
    current.rayon_threads === (preset.rayon_threads ?? null) &&
    current.tokio_worker_threads === (preset.tokio_worker_threads ?? null) &&
    current.tokio_max_blocking_threads === (preset.tokio_max_blocking_threads ?? null) &&
    current.torch_threads === (preset.torch_threads ?? null) &&
    current.llm_threads === (preset.llm_threads ?? null) &&
    current.max_in_flight_pages === (preset.max_in_flight_pages ?? null) &&
    current.model_keep_alive_secs === (preset.model_keep_alive_secs ?? null) &&
    current.flush_gpu_cache_after_stage === Boolean(preset.flush_gpu_cache_after_stage) &&
    current.cudnn_benchmark === Boolean(preset.cudnn_benchmark)
  )
}

/** Customisable hardware settings (GPU selection, Cool/Balanced/Performance/Max
 * presets, CPU thread pools, pipeline concurrency, and GPU memory caching) with
 * upstream `koharu-rs/koharu` defaults. */
export function HardwarePreferences({
  value,
  defaults,
  onChange,
}: {
  value: HardwareConfig
  defaults?: HardwareConfig
  onChange: (value: HardwareConfig) => void
}) {
  const { t } = useTranslation()
  const gpus = useHardware().data
  const caps = useHardwareCapabilities().data

  const current = normalized(value)
  const baseline = normalized(defaults ?? DEFAULT_HARDWARE_CONFIG)

  const logicalCores = Math.max(1, caps?.logical_cores ?? 8)
  const physicalCores = Math.max(1, caps?.physical_cores ?? logicalCores)
  const perfCores = Math.max(1, caps?.performance_cores ?? physicalCores)
  const defaultLlmThreads = caps?.default_llm_threads ?? Math.min(physicalCores, 8)
  const defaultInFlight = caps?.default_max_in_flight_pages ?? 3
  const defaultKeepAlive = caps?.default_model_keep_alive_secs ?? 300

  const isModified =
    current.device !== baseline.device ||
    current.rayon_threads !== baseline.rayon_threads ||
    current.tokio_worker_threads !== baseline.tokio_worker_threads ||
    current.tokio_max_blocking_threads !== baseline.tokio_max_blocking_threads ||
    current.torch_threads !== baseline.torch_threads ||
    current.llm_threads !== baseline.llm_threads ||
    current.max_in_flight_pages !== baseline.max_in_flight_pages ||
    current.model_keep_alive_secs !== baseline.model_keep_alive_secs ||
    current.flush_gpu_cache_after_stage !== baseline.flush_gpu_cache_after_stage ||
    current.parallel_stages !== baseline.parallel_stages ||
    current.cudnn_enabled !== baseline.cudnn_enabled ||
    current.cudnn_benchmark !== baseline.cudnn_benchmark

  // Whether hardware/threading/in-flight knobs match upstream Koharu defaults,
  // independent of the orthogonal `parallel_stages` switch so toggling parallel
  // processing stacks cleanly on top of Koharu Defaults or any preset.
  const isUpstreamPreset = matchesPreset(current, baseline)

  const needsRestart =
    caps !== undefined &&
    (current.device !== (caps.startup_device ?? null) ||
      current.rayon_threads !== (caps.startup_rayon_threads ?? null) ||
      current.tokio_worker_threads !== (caps.startup_tokio_worker_threads ?? null) ||
      current.tokio_max_blocking_threads !== (caps.startup_tokio_max_blocking_threads ?? null))

  const hasCudaOrRocm =
    gpus?.some((gpu) => gpu.device.backend.kind === 'cuda' || gpu.device.backend.kind === 'rocm') ??
    false
  const hasCuda = gpus?.some((gpu) => gpu.device.backend.kind === 'cuda') ?? false

  const clampCores = (n: number, min = 1, max = logicalCores) =>
    Math.max(min, Math.min(max, Math.round(n)))

  const coolThreads = clampCores(Math.floor(perfCores / 2), Math.min(2, logicalCores), 4)
  const balancedRayon = clampCores(perfCores - 1, Math.min(2, logicalCores), 8)
  const balancedTokio = clampCores(perfCores, Math.min(2, logicalCores), 6)
  const balancedTorch = clampCores(perfCores, 1, 8)
  const balancedLlm = clampCores(perfCores, Math.min(2, logicalCores), 8)
  const perfRayon = clampCores(
    Math.max(perfCores, Math.round(physicalCores * 0.75)),
    Math.min(4, logicalCores),
    logicalCores,
  )
  const perfTokio = clampCores(
    Math.max(perfCores, Math.ceil(physicalCores / 2)),
    Math.min(4, logicalCores),
    Math.min(12, logicalCores),
  )
  const perfLlm = clampCores(
    Math.max(perfCores, Math.min(physicalCores, 12)),
    Math.min(4, logicalCores),
    logicalCores,
  )

  const presets: ReadonlyArray<{
    id: HardwarePresetId
    icon: LucideIcon
    config: HardwareConfig
  }> = [
    {
      id: 'cool',
      icon: ThermometerSnowflake,
      config: {
        ...current,
        rayon_threads: coolThreads,
        tokio_worker_threads: coolThreads,
        tokio_max_blocking_threads: 8,
        torch_threads: coolThreads,
        llm_threads: coolThreads,
        max_in_flight_pages: 1,
        model_keep_alive_secs: 120,
        flush_gpu_cache_after_stage: true,
        cudnn_benchmark: false,
      },
    },
    {
      id: 'balanced',
      icon: Gauge,
      config: {
        ...current,
        rayon_threads: balancedRayon,
        tokio_worker_threads: balancedTokio,
        tokio_max_blocking_threads: 16,
        torch_threads: balancedTorch,
        llm_threads: balancedLlm,
        max_in_flight_pages: defaultInFlight,
        model_keep_alive_secs: defaultKeepAlive,
        flush_gpu_cache_after_stage: false,
        cudnn_benchmark: false,
      },
    },
    {
      id: 'performance',
      icon: Zap,
      config: {
        ...current,
        rayon_threads: perfRayon,
        tokio_worker_threads: perfTokio,
        tokio_max_blocking_threads: 64,
        torch_threads: perfRayon,
        llm_threads: perfLlm,
        max_in_flight_pages: 6,
        model_keep_alive_secs: 600,
        flush_gpu_cache_after_stage: false,
        cudnn_benchmark: hasCuda,
      },
    },
    {
      id: 'max',
      icon: Flame,
      config: {
        ...current,
        rayon_threads: logicalCores,
        tokio_worker_threads: logicalCores,
        tokio_max_blocking_threads: 512,
        torch_threads: logicalCores,
        llm_threads: logicalCores,
        max_in_flight_pages: 16,
        model_keep_alive_secs: 1800,
        flush_gpu_cache_after_stage: false,
        cudnn_benchmark: hasCuda,
      },
    },
  ]

  const resetHardware = () => onChange({ ...baseline })
  const applyUpstreamPreset = () =>
    onChange({
      ...baseline,
      device: current.device,
      parallel_stages: current.parallel_stages,
    })
  const activePresetLabel = isUpstreamPreset
    ? t('settings.hardware.upstreamPreset')
    : (() => {
        const matched = presets.find((p) => matchesPreset(current, p.config))
        return matched
          ? t(`settings.hardware.presetProfiles.${matched.id}.label`)
          : t('settings.hardware.customProfile')
      })()

  const cpuSummary =
    perfCores > 0 && perfCores < physicalCores
      ? t('settings.hardware.cpuSummaryMac', {
          performance: perfCores,
          physical: physicalCores,
          logical: logicalCores,
        })
      : t('settings.hardware.cpuSummary', {
          physical: physicalCores,
          logical: logicalCores,
        })

  return (
    <PreferencePage
      title={t('settings.hardware.title')}
      description={t('settings.hardware.description')}
      onReset={resetHardware}
      resetDisabled={!isModified}
    >
      {needsRestart && (
        <div
          role='status'
          className='flex items-center gap-2.5 rounded-xl border border-amber-500/35 bg-amber-500/10 px-4 py-3 text-[11px] text-amber-200'
        >
          <RefreshCw className='size-4 shrink-0 text-amber-400' />
          <span>{t('settings.hardware.restartNotice')}</span>
        </div>
      )}

      <PreferenceSection title={t('settings.hardware.gpus')} description={cpuSummary}>
        {/* Automatic GPU selection row (upstream default) */}
        <button
          type='button'
          onClick={() => onChange({ ...current, device: null })}
          aria-pressed={current.device === null}
          className={cn(
            'flex w-full items-center gap-3.5 py-3.5 text-left transition-colors outline-none',
            current.device === null
              ? 'text-foreground'
              : 'text-muted-foreground hover:text-foreground',
          )}
        >
          <div
            className={cn(
              'grid size-9 shrink-0 place-items-center rounded-lg [&>svg]:size-4.5',
              current.device === null
                ? 'bg-primary/15 text-primary'
                : 'bg-muted text-muted-foreground',
            )}
          >
            <Sparkles />
          </div>
          <div className='min-w-0 flex-1'>
            <div className='flex flex-wrap items-center gap-2'>
              <p className='text-[12px] font-medium text-foreground'>
                {t('settings.hardware.autoGpu')}
              </p>
              {current.device === null && (
                <span className='inline-flex items-center gap-1 rounded-md bg-primary/15 px-1.5 py-0.5 text-[10px] font-medium text-primary'>
                  <Check className='size-2.5' />
                  {t('settings.hardware.activeBadge')}
                </span>
              )}
            </div>
            <p className='mt-0.5 text-[11px] text-muted-foreground'>
              {t('settings.hardware.autoDescription')}
            </p>
          </div>
        </button>

        {gpus === undefined ? (
          <Row
            icon={<LoaderCircle className='animate-spin' />}
            tint='bg-muted text-muted-foreground'
          >
            <p className='text-[11px] text-muted-foreground'>{t('settings.hardware.preparing')}</p>
          </Row>
        ) : (
          <>
            {!hasUsableGpu(gpus) && (
              <Row icon={<CircleAlert />} tint='bg-destructive/10 text-destructive'>
                <p className='text-[11px] text-muted-foreground'>{t('settings.hardware.none')}</p>
              </Row>
            )}
            {gpus.map((gpu) => (
              <GpuRow
                key={`${gpu.device.name}-${gpu.device.index}`}
                gpu={gpu}
                selected={current.device === gpu.device.name}
                onSelect={() => {
                  if (isSelectableGpu(gpu)) {
                    onChange({ ...current, device: gpu.device.name })
                  }
                }}
              />
            ))}
          </>
        )}
      </PreferenceSection>

      <PreferenceSection
        title={t('settings.hardware.presets')}
        description={t('settings.hardware.presetsDescription')}
      >
        <div className='space-y-3 py-3.5'>
          <div className='grid grid-cols-2 gap-2 sm:grid-cols-4'>
            {presets.map(({ id, icon: Icon, config }) => {
              const active = matchesPreset(current, config)
              return (
                <button
                  key={id}
                  type='button'
                  aria-pressed={active}
                  onClick={() => onChange(config)}
                  className={cn(
                    'flex flex-col items-start gap-1 rounded-xl border px-3 py-2.5 text-left transition-colors outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50',
                    active
                      ? 'border-primary/60 bg-primary/12 text-foreground'
                      : 'border-border/80 bg-background/40 text-muted-foreground hover:border-foreground/25 hover:text-foreground',
                  )}
                >
                  <div className='flex w-full items-center gap-1.5'>
                    <Icon
                      className={cn(
                        'size-3.5 shrink-0',
                        active ? 'text-primary' : 'text-muted-foreground',
                      )}
                    />
                    <span className='text-[12px] font-medium text-foreground'>
                      {t(`settings.hardware.presetProfiles.${id}.label`)}
                    </span>
                    {active && <Check className='ml-auto size-3 shrink-0 text-primary' />}
                  </div>
                  <p className='text-[10px] leading-3.5 text-muted-foreground'>
                    {t(`settings.hardware.presetProfiles.${id}.description`)}
                  </p>
                </button>
              )
            })}
          </div>

          <div className='flex flex-wrap items-center justify-between gap-2 pt-0.5'>
            <Button
              type='button'
              size='sm'
              variant={isUpstreamPreset ? 'secondary' : 'outline'}
              aria-pressed={isUpstreamPreset}
              className='h-8 gap-1.5 text-[11px]'
              onClick={applyUpstreamPreset}
            >
              <Sparkles className='size-3.5' />
              {t('settings.hardware.upstreamPreset')}
              {isUpstreamPreset && <Check className='size-3 text-primary' />}
            </Button>
            <div className='flex items-center gap-1.5 text-[10px] text-muted-foreground'>
              <Cpu className='size-3.5' />
              <span>{cpuSummary}</span>
            </div>
          </div>
        </div>

        <PreferenceRow
          title={t('settings.hardware.parallelStages')}
          description={
            current.parallel_stages
              ? t('settings.hardware.parallelStagesActiveDescription', {
                  preset: activePresetLabel,
                })
              : t('settings.hardware.parallelStagesInactiveDescription', {
                  preset: activePresetLabel,
                })
          }
          onReset={
            current.parallel_stages !== baseline.parallel_stages
              ? () => onChange({ ...current, parallel_stages: baseline.parallel_stages })
              : undefined
          }
        >
          <Switch
            aria-label={t('settings.hardware.parallelStages')}
            checked={current.parallel_stages}
            onCheckedChange={(parallel_stages) => onChange({ ...current, parallel_stages })}
          />
        </PreferenceRow>
      </PreferenceSection>

      <PreferenceSection
        title={t('settings.hardware.threadingSection')}
        description={t('settings.hardware.threadingSectionDescription')}
      >
        <PreferenceRow
          title={t('settings.hardware.rayonThreads')}
          description={t('settings.hardware.rayonThreadsDescription')}
          onReset={
            current.rayon_threads !== baseline.rayon_threads
              ? () => onChange({ ...current, rayon_threads: baseline.rayon_threads })
              : undefined
          }
        >
          <NumberField
            label={t('settings.hardware.rayonThreads')}
            value={current.rayon_threads}
            min={1}
            max={logicalCores}
            step={1}
            integer
            placeholder={t('settings.hardware.defaultPlaceholder', { value: logicalCores })}
            onChange={(rayon_threads) => onChange({ ...current, rayon_threads })}
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.hardware.tokioWorkerThreads')}
          description={t('settings.hardware.tokioWorkerThreadsDescription')}
          onReset={
            current.tokio_worker_threads !== baseline.tokio_worker_threads
              ? () => onChange({ ...current, tokio_worker_threads: baseline.tokio_worker_threads })
              : undefined
          }
        >
          <NumberField
            label={t('settings.hardware.tokioWorkerThreads')}
            value={current.tokio_worker_threads}
            min={1}
            max={logicalCores}
            step={1}
            integer
            placeholder={t('settings.hardware.defaultPlaceholder', { value: logicalCores })}
            onChange={(tokio_worker_threads) => onChange({ ...current, tokio_worker_threads })}
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.hardware.tokioBlockingThreads')}
          description={t('settings.hardware.tokioBlockingThreadsDescription')}
          onReset={
            current.tokio_max_blocking_threads !== baseline.tokio_max_blocking_threads
              ? () =>
                  onChange({
                    ...current,
                    tokio_max_blocking_threads: baseline.tokio_max_blocking_threads,
                  })
              : undefined
          }
        >
          <NumberField
            label={t('settings.hardware.tokioBlockingThreads')}
            value={current.tokio_max_blocking_threads}
            min={1}
            max={512}
            step={1}
            integer
            placeholder={t('settings.hardware.defaultPlaceholder', { value: 512 })}
            onChange={(tokio_max_blocking_threads) =>
              onChange({ ...current, tokio_max_blocking_threads })
            }
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.hardware.torchThreads')}
          description={t('settings.hardware.torchThreadsDescription')}
          onReset={
            current.torch_threads !== baseline.torch_threads
              ? () => onChange({ ...current, torch_threads: baseline.torch_threads })
              : undefined
          }
        >
          <NumberField
            label={t('settings.hardware.torchThreads')}
            value={current.torch_threads}
            min={1}
            max={logicalCores}
            step={1}
            integer
            placeholder={t('model.default')}
            onChange={(torch_threads) => onChange({ ...current, torch_threads })}
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.hardware.llmThreads')}
          description={t('settings.hardware.llmThreadsDescription')}
          onReset={
            current.llm_threads !== baseline.llm_threads
              ? () => onChange({ ...current, llm_threads: baseline.llm_threads })
              : undefined
          }
        >
          <NumberField
            label={t('settings.hardware.llmThreads')}
            value={current.llm_threads}
            min={1}
            max={logicalCores}
            step={1}
            integer
            placeholder={t('settings.hardware.defaultPlaceholder', { value: defaultLlmThreads })}
            onChange={(llm_threads) => onChange({ ...current, llm_threads })}
          />
        </PreferenceRow>
      </PreferenceSection>

      <PreferenceSection
        title={t('settings.hardware.pipelineSection')}
        description={t('settings.hardware.pipelineSectionDescription')}
      >
        <PreferenceRow
          title={t('settings.hardware.maxInFlightPages')}
          description={t('settings.hardware.maxInFlightPagesDescription')}
          onReset={
            current.max_in_flight_pages !== baseline.max_in_flight_pages
              ? () => onChange({ ...current, max_in_flight_pages: baseline.max_in_flight_pages })
              : undefined
          }
        >
          <NumberField
            label={t('settings.hardware.maxInFlightPages')}
            value={current.max_in_flight_pages}
            min={1}
            max={16}
            step={1}
            integer
            placeholder={t('settings.hardware.defaultPlaceholder', { value: defaultInFlight })}
            onChange={(max_in_flight_pages) => onChange({ ...current, max_in_flight_pages })}
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.hardware.modelKeepAlive')}
          description={t('settings.hardware.modelKeepAliveDescription')}
          onReset={
            current.model_keep_alive_secs !== baseline.model_keep_alive_secs
              ? () =>
                  onChange({
                    ...current,
                    model_keep_alive_secs: baseline.model_keep_alive_secs,
                  })
              : undefined
          }
        >
          <NumberField
            label={t('settings.hardware.modelKeepAlive')}
            value={current.model_keep_alive_secs}
            min={0}
            max={3600}
            step={30}
            integer
            placeholder={t('settings.hardware.defaultPlaceholder', { value: defaultKeepAlive })}
            onChange={(model_keep_alive_secs) => onChange({ ...current, model_keep_alive_secs })}
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.hardware.flushGpuCache')}
          description={t('settings.hardware.flushGpuCacheDescription')}
          onReset={
            current.flush_gpu_cache_after_stage !== baseline.flush_gpu_cache_after_stage
              ? () =>
                  onChange({
                    ...current,
                    flush_gpu_cache_after_stage: baseline.flush_gpu_cache_after_stage,
                  })
              : undefined
          }
        >
          <Switch
            aria-label={t('settings.hardware.flushGpuCache')}
            checked={current.flush_gpu_cache_after_stage}
            onCheckedChange={(flush_gpu_cache_after_stage) =>
              onChange({ ...current, flush_gpu_cache_after_stage })
            }
          />
        </PreferenceRow>

        {hasCudaOrRocm && (
          <PreferenceRow
            title={t('settings.hardware.cudnnEnabled')}
            description={t('settings.hardware.cudnnEnabledDescription')}
            onReset={
              current.cudnn_enabled !== baseline.cudnn_enabled
                ? () => onChange({ ...current, cudnn_enabled: baseline.cudnn_enabled })
                : undefined
            }
          >
            <Switch
              aria-label={t('settings.hardware.cudnnEnabled')}
              checked={current.cudnn_enabled ?? true}
              onCheckedChange={(cudnn_enabled) => onChange({ ...current, cudnn_enabled })}
            />
          </PreferenceRow>
        )}

        {hasCuda && (
          <PreferenceRow
            title={t('settings.hardware.cudnnBenchmark')}
            description={t('settings.hardware.cudnnBenchmarkDescription')}
            onReset={
              current.cudnn_benchmark !== baseline.cudnn_benchmark
                ? () => onChange({ ...current, cudnn_benchmark: baseline.cudnn_benchmark })
                : undefined
            }
          >
            <Switch
              aria-label={t('settings.hardware.cudnnBenchmark')}
              checked={current.cudnn_benchmark}
              onCheckedChange={(cudnn_benchmark) => onChange({ ...current, cudnn_benchmark })}
            />
          </PreferenceRow>
        )}
      </PreferenceSection>
    </PreferencePage>
  )
}

/** A GPU, its API, and what the runtime makes of it: selectable when usable or running, with
 * memory usage while active, and driver/architecture details when unusable. */
function GpuRow({
  gpu,
  selected,
  onSelect,
}: {
  gpu: Gpu
  selected: boolean
  onSelect: () => void
}) {
  const { t } = useTranslation()
  const { status } = gpu
  const [Icon, tint] = tiles[status.kind]
  const selectable = isSelectableGpu(gpu)

  const content = (
    <Row icon={<Icon />} tint={selected ? 'bg-primary/15 text-primary' : tint}>
      <div className='flex min-w-0 items-center gap-4'>
        <div className='min-w-0 flex-1'>
          <div className='flex flex-wrap items-center gap-x-2 gap-y-1'>
            <p className='text-[12px] font-medium break-words'>{gpu.device.description}</p>
            <BackendBadge backend={gpu.device.backend} />
            {selected && (
              <span className='inline-flex items-center gap-1 rounded-md bg-primary/15 px-1.5 py-0.5 text-[10px] font-medium text-primary'>
                <Check className='size-2.5' />
                {status.kind === 'running'
                  ? t('settings.hardware.activeBadge')
                  : t('settings.hardware.selectedPending')}
              </span>
            )}
          </div>
          {status.kind === 'running' ? (
            <p className='mt-1 text-[11px] text-muted-foreground'>
              {t('settings.hardware.running')}
            </p>
          ) : status.kind === 'usable' ? (
            <p className='mt-1 text-[11px] text-muted-foreground'>
              {selected ? t('settings.hardware.selectedPending') : t('settings.hardware.usable')}
            </p>
          ) : (
            <p
              className={cn(
                'mt-1 text-[11px] leading-4 break-words',
                status.kind === 'failed' ? 'text-destructive select-text' : 'text-muted-foreground',
              )}
            >
              {describeProblem(status, t)}
            </p>
          )}
        </div>
        {status.kind === 'running' && (
          <div className='grid w-40 shrink-0 gap-1.5'>
            <p className='text-right text-[11px] tabular-nums'>
              {describeMemory(status.memory, t)}
            </p>
            <div aria-hidden className='h-1 overflow-hidden rounded-full bg-muted'>
              <div
                className='h-full rounded-full bg-foreground/60'
                style={{ width: `${(1 - status.memory.free / status.memory.total) * 100}%` }}
              />
            </div>
          </div>
        )}
        {status.kind === 'unusable' && status.reason.kind === 'driver' && (
          <Button
            size='sm'
            variant='outline'
            className='h-8 shrink-0 gap-1.5 text-[11px]'
            onClick={(event) => {
              event.stopPropagation()
              void openUrl('https://www.nvidia.com/drivers').catch(() => undefined)
            }}
          >
            <ExternalLink className='size-3.5' />
            {t('settings.hardware.getDrivers')}
          </Button>
        )}
      </div>
    </Row>
  )

  if (!selectable) {
    return content
  }

  return (
    <button
      type='button'
      onClick={onSelect}
      aria-pressed={selected}
      className='block w-full text-left transition-colors outline-none hover:bg-foreground/[0.02]'
    >
      {content}
    </button>
  )
}

/** A row of the section: a tinted tile holding `icon`, then what it's about. */
function Row({
  icon,
  tint,
  children,
}: {
  icon: React.ReactNode
  tint: string
  children: React.ReactNode
}) {
  return (
    <div className='flex items-center gap-3.5 py-3.5'>
      <div
        className={cn('grid size-9 shrink-0 place-items-center rounded-lg [&>svg]:size-4.5', tint)}
      >
        {icon}
      </div>
      <div className='min-w-0 flex-1'>{children}</div>
    </div>
  )
}
