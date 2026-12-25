'use client'

import {
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  Play,
  RotateCcw,
  Settings,
  Sparkles,
} from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { MenuPanel } from '@/components/controls/MenuPanel'
import { ModelPicker } from '@/components/controls/ModelPicker'
import { OutputPicker } from '@/components/controls/OutputPicker'
import { NumberField } from '@/components/preferences/PreferenceFields'
import { modelName, vendorOf } from '@/lib/models'
import {
  resumePipelineRun,
  retryPipelineRun,
  useModels,
  usePreferences,
  useProject,
  useSavePreferences,
} from '@/lib/queries'
import {
  pipelineStages,
  resumePlanForJobs,
  retryPlanForJobs,
  useKoharuStore,
  type PipelineScope,
} from '@/lib/store'
import { languageName } from '@/lib/translation'
import type { Batching, Model, Preferences, Stage, TranslatorConfig } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'
import { cn } from '@koharu/ui/lib/utils'

type SelectorView = 'root' | 'model' | 'scope' | 'stages' | 'output' | 'batching'

const batchModes: readonly Batching['mode'][] = ['auto', 'single', 'halving', 'all', 'custom']

export function InferenceControl({
  onRun,
  disabled,
  untranslatedCount = 0,
}: {
  onRun: (scope: PipelineScope, stages: Stage[]) => void
  disabled: boolean
  untranslatedCount?: number
}) {
  const { t } = useTranslation()
  const project = useProject().data
  const scope = useKoharuStore((state) => state.processingScope)
  const stages = useKoharuStore((state) => state.processingStages)
  const setScope = useKoharuStore((state) => state.setProcessingScope)
  const setStages = useKoharuStore((state) => state.setProcessingStages)
  const running = useKoharuStore((state) =>
    Object.values(state.jobs).some((job) => job.state === 'running'),
  )
  const jobs = useKoharuStore((state) => state.jobs)
  const selectedPages = useKoharuStore((state) => state.selectedPages)
  const unavailable =
    (scope === 'selected-pages' && selectedPages.length === 0) ||
    (scope === 'untranslated-pages' && untranslatedCount === 0)

  const retryPlan = useMemo(() => {
    const pageIds = new Set((project?.pages ?? []).map((p) => p.id))
    return retryPlanForJobs(Object.values(jobs), pageIds)
  }, [jobs, project?.pages])

  const resumePlan = useMemo(() => {
    const pageIds = new Set((project?.pages ?? []).map((p) => p.id))
    return resumePlanForJobs(Object.values(jobs), pageIds)
  }, [jobs, project?.pages])

  const retryFailed = () => {
    if (retryPlan.runIds.length === 0) return
    for (const id of retryPlan.runIds) retryPipelineRun(id)
  }

  const resumeStopped = () => {
    if (resumePlan.runIds.length === 0) return
    const pageIds = new Set((project?.pages ?? []).map((p) => p.id))
    for (const id of resumePlan.runIds) {
      const job = jobs[String(id)]
      const plan = job ? resumePlanForJobs([job], pageIds) : resumePlan
      resumePipelineRun(id, { pages: plan.pages, stages: plan.stages })
    }
  }

  return (
    <div className='flex items-center gap-1'>
      <RuntimeSelector
        scope={scope}
        stages={stages}
        selectionCount={selectedPages.length}
        untranslatedCount={untranslatedCount}
        running={Boolean(running)}
        onScopeChange={setScope}
        onStagesChange={setStages}
      />

      <Button
        type='button'
        size='sm'
        className='h-7 rounded-lg bg-primary px-2.5 text-[11px] text-primary-foreground hover:bg-primary/90'
        disabled={disabled || unavailable}
        aria-label={t('inference.runProcessing')}
        onClick={() => onRun(scope, stages)}
      >
        <Play className='size-3' />
        <span>{t('inference.run')}</span>
      </Button>

      {resumePlan.runIds.length > 0 && (
        <Tooltip>
          <TooltipTrigger
            render={
              <Button
                type='button'
                size='sm'
                variant='outline'
                className='h-7 gap-1 rounded-lg px-2 text-[11px]'
                disabled={disabled}
                aria-label={t('inference.resumeStopped', { count: resumePlan.pages.length })}
                onClick={resumeStopped}
              />
            }
          >
            <Play className='size-3 fill-current' />
            <span>{t('activity.resume')}</span>
          </TooltipTrigger>
          <TooltipContent side='bottom'>
            {t('inference.resumeStopped', { count: resumePlan.pages.length })}
          </TooltipContent>
        </Tooltip>
      )}

      {retryPlan.runIds.length > 0 && (
        <Tooltip>
          <TooltipTrigger
            render={
              <Button
                type='button'
                size='sm'
                variant='outline'
                className='h-7 gap-1 rounded-lg px-2 text-[11px]'
                disabled={disabled}
                aria-label={t('inference.retryFailed', { count: retryPlan.pages.length })}
                onClick={retryFailed}
              />
            }
          >
            <RotateCcw className='size-3' />
            <span>{t('activity.retry')}</span>
          </TooltipTrigger>
          <TooltipContent side='bottom'>
            {t('inference.retryFailed', { count: retryPlan.pages.length })}
          </TooltipContent>
        </Tooltip>
      )}
    </div>
  )
}

function RuntimeSelector({
  scope,
  stages,
  selectionCount,
  untranslatedCount,
  running,
  onScopeChange,
  onStagesChange,
}: {
  scope: PipelineScope
  stages: Stage[]
  selectionCount: number
  untranslatedCount: number
  running: boolean
  onScopeChange: (scope: PipelineScope) => void
  onStagesChange: (stages: Stage[]) => void
}) {
  const { t, i18n } = useTranslation()
  const [open, setOpen] = useState(false)
  const [view, setView] = useState<SelectorView>('root')
  const preferences = usePreferences().data
  const models = useModels()
  const saveModel = useSavePreferences()
  const saveOutput = useSavePreferences()
  const saveBatching = useSavePreferences()
  const setSettingsOpen = useKoharuStore((state) => state.setSettingsOpen)
  const translator = preferences?.pipeline.translator ?? null
  const model = translator?.model || null
  const choices = availableModels(model, models.data ?? [])
  const selectedModelInfo = choices.find((m) => m.reference === model) ?? null
  const modelLabel = model ? modelName(choices, model) : t('inference.noModel')
  const target = translator?.target
  const outputLabel = target ? languageName(target, i18n.language) : t('inference.notSet')
  const batching: Batching = translator?.batching ?? { mode: 'single' }
  const useBatchApi = translator?.use_batch_api ?? true
  const batchApiSupported = Boolean(selectedModelInfo?.batch_api?.supported)
  const effectiveBatchApi = batchApiSupported && useBatchApi
  const customPages = batching.mode === 'custom' ? batching.pages : 4
  const batchingLabel = effectiveBatchApi
    ? (selectedModelInfo?.batch_api?.api_name ?? t('settings.translation.officialBatchApi'))
    : batching.mode === 'custom'
      ? t('inference.batchingCustomShort', { count: batching.pages })
      : t(`settings.pipeline.translator.batchModes.${batching.mode}`)

  /** The preferences with the translator's section changed. */
  const withTranslator = (preferences: Preferences, change: Partial<TranslatorConfig>) => ({
    ...preferences,
    pipeline: {
      ...preferences.pipeline,
      translator: { ...preferences.pipeline.translator, ...change },
    },
  })

  const handleOpenChange = (next: boolean) => {
    setOpen(next)
    setView('root')
    if (next) void models.refetch()
  }

  const chooseModel = (next: string) => {
    if (!preferences || saveModel.isPending) return
    if (next === model) {
      setView('root')
      return
    }
    saveModel.mutate(withTranslator(preferences, { model: next }))
  }

  const chooseScope = (next: PipelineScope) => {
    onScopeChange(next)
    setView('root')
  }

  const chooseOutput = (next: string) => {
    if (!preferences || saveOutput.isPending) return
    saveOutput.mutate(withTranslator(preferences, { target: next }))
  }

  const toggleBatchApi = () => {
    if (!preferences || saveBatching.isPending || !batchApiSupported) return
    saveBatching.mutate(withTranslator(preferences, { use_batch_api: !effectiveBatchApi }))
  }

  const chooseBatching = (mode: Batching['mode']) => {
    if (!preferences || saveBatching.isPending || effectiveBatchApi) return
    const next: Batching =
      mode === 'custom' ? { mode: 'custom', pages: Math.max(1, customPages) } : { mode }
    saveBatching.mutate(withTranslator(preferences, { batching: next }))
    if (mode !== 'custom') setView('root')
  }

  const updateCustomPages = (pages: number | null) => {
    if (!preferences || pages === null) return
    saveBatching.mutate(
      withTranslator(preferences, { batching: { mode: 'custom', pages: Math.max(1, pages) } }),
    )
  }

  const toggleStage = (stage: Stage) => {
    if (stages.includes(stage)) {
      if (stages.length > 1) onStagesChange(stages.filter((candidate) => candidate !== stage))
      return
    }
    onStagesChange(
      pipelineStages.filter((candidate) => candidate === stage || stages.includes(candidate)),
    )
  }

  return (
    <Popover open={open} onOpenChange={handleOpenChange}>
      <PopoverTrigger
        type='button'
        aria-label={t('inference.selector')}
        className={cn(
          'flex h-7 max-w-52 items-center gap-1.5 rounded-lg border border-border/60 bg-[var(--surface-well)] px-2.5 text-[10px] text-foreground/85 transition-colors outline-none hover:border-border hover:bg-foreground/[0.1] hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/25 data-open:border-primary/40 data-open:bg-primary/10 data-open:text-foreground',
          running && 'text-foreground',
        )}
      >
        {running ? (
          <Sparkles className='size-3 shrink-0 text-primary' />
        ) : (
          <Bot className='size-3 shrink-0 text-primary' />
        )}
        <span className='min-w-0 truncate'>{modelLabel}</span>
        <ChevronDown className='size-3 shrink-0' />
      </PopoverTrigger>

      <PopoverContent align='end' sideOffset={4} className='w-72 gap-0 overflow-hidden p-1'>
        {view === 'root' && (
          <div className='grid gap-0.5' aria-label={t('inference.shortcuts')}>
            <SelectorRow
              label={t('inference.model')}
              value={modelLabel}
              onClick={() => setView('model')}
            />
            <SelectorRow
              label={t('inference.scope')}
              value={t(`inference.scopeShort.${scope}`)}
              onClick={() => setView('scope')}
            />
            <SelectorRow
              label={t('inference.stages')}
              value={
                stages.length === 1
                  ? t(`phase.${stages[0]}`)
                  : t('inference.stageCount', { count: stages.length })
              }
              onClick={() => setView('stages')}
            />
            <SelectorRow
              label={t('inference.output')}
              value={outputLabel}
              onClick={() => setView('output')}
            />
            <SelectorRow
              label={t('inference.batching')}
              value={batchingLabel}
              onClick={() => setView('batching')}
            />
            <div className='my-1 border-t border-border/70' />
            <Button
              type='button'
              variant='ghost'
              size='sm'
              className='h-7 justify-start gap-2 rounded-md px-2 text-[11px] font-normal text-muted-foreground hover:bg-primary/10 hover:text-foreground'
              onClick={() => {
                setOpen(false)
                setSettingsOpen(true, 'translation')
              }}
            >
              <Settings className='size-3.5' /> {t('menu.settings')}
            </Button>
          </div>
        )}

        {view === 'model' && (
          <ModelPicker
            value={model}
            models={choices}
            loading={models.isFetching}
            disabled={saveModel.isPending}
            onBack={() => setView('root')}
            onSelect={chooseModel}
          />
        )}

        {view === 'scope' && (
          <MenuPanel title={t('inference.scope')} onBack={() => setView('root')}>
            <div className='grid min-w-0 gap-0.5'>
              <SelectorOption
                value='selected-pages'
                label={t('inference.selectedPages')}
                detail={
                  selectionCount
                    ? t('inference.selectedCount', { count: selectionCount })
                    : t('inference.selectPagesFirst')
                }
                selected={scope === 'selected-pages'}
                disabled={selectionCount === 0}
                onSelect={chooseScope}
              />
              <SelectorOption
                value='untranslated-pages'
                label={t('inference.untranslatedPages')}
                detail={
                  untranslatedCount
                    ? t('inference.untranslatedCount', { count: untranslatedCount })
                    : t('inference.allTranslated')
                }
                selected={scope === 'untranslated-pages'}
                disabled={untranslatedCount === 0}
                onSelect={chooseScope}
              />
              <SelectorOption
                value='project'
                label={t('inference.entireProject')}
                detail={t('inference.entireProjectDescription')}
                selected={scope === 'project'}
                onSelect={chooseScope}
              />
            </div>
          </MenuPanel>
        )}

        {view === 'stages' && (
          <MenuPanel title={t('inference.pipelineStages')} onBack={() => setView('root')}>
            <div className='grid min-w-0 gap-0.5'>
              {pipelineStages.map((stage) => (
                <SelectorOption
                  key={stage}
                  value={stage}
                  label={t(`phase.${stage}`)}
                  detail={t(`phaseDescription.${stage}`)}
                  selected={stages.includes(stage)}
                  onSelect={toggleStage}
                />
              ))}
            </div>
          </MenuPanel>
        )}

        {view === 'output' && (
          <OutputPicker
            targetLanguage={translator?.target ?? 'en'}
            disabled={!preferences || saveOutput.isPending}
            saving={saveOutput.isPending}
            onBack={() => setView('root')}
            onChange={chooseOutput}
          />
        )}

        {view === 'batching' && (
          <MenuPanel title={t('inference.batching')} onBack={() => setView('root')}>
            <div className='grid min-w-0 gap-0.5'>
              <SelectorOption
                value='batch_api'
                label={
                  selectedModelInfo?.batch_api?.api_name ??
                  t('settings.translation.officialBatchApi')
                }
                detail={
                  batchApiSupported
                    ? [
                        selectedModelInfo?.batch_api?.discount,
                        t('settings.translation.officialBatchApiShort'),
                      ]
                        .filter(Boolean)
                        .join(' · ')
                    : (selectedModelInfo?.batch_api?.unavailable_reason ??
                      t('settings.translation.officialBatchApiUnsupported', {
                        provider: modelLabel,
                      }))
                }
                selected={effectiveBatchApi}
                disabled={!preferences || saveBatching.isPending || !batchApiSupported}
                onSelect={() => toggleBatchApi()}
              />
              <div className='my-1 border-t border-border/70' />
              {batchModes.map((mode) => (
                <SelectorOption
                  key={mode}
                  value={mode}
                  label={t(`settings.pipeline.translator.batchModes.${mode}`)}
                  detail={
                    mode === 'auto' && selectedModelInfo?.auto_batch?.provider_label
                      ? t('settings.translation.autoBatchDetected', {
                          provider: selectedModelInfo.auto_batch.provider_label,
                        })
                      : t(`settings.translation.batchingModeDescriptions.${mode}`)
                  }
                  selected={!effectiveBatchApi && batching.mode === mode}
                  disabled={!preferences || saveBatching.isPending || effectiveBatchApi}
                  onSelect={chooseBatching}
                />
              ))}
              {!effectiveBatchApi && batching.mode === 'custom' && (
                <div className='mt-1 border-t border-border/60 px-2 pt-2 pb-1'>
                  <NumberField
                    label={t('settings.pipeline.translator.batchPages')}
                    value={batching.pages}
                    min={1}
                    max={100}
                    step={1}
                    integer
                    onChange={updateCustomPages}
                  />
                </div>
              )}
            </div>
          </MenuPanel>
        )}
      </PopoverContent>
    </Popover>
  )
}

function SelectorRow({
  label,
  value,
  onClick,
}: {
  label: string
  value: string
  onClick: () => void
}) {
  return (
    <Button
      type='button'
      variant='ghost'
      size='sm'
      aria-label={`${label} ${value}`}
      className='h-7 min-w-0 justify-start gap-3 overflow-hidden rounded-md px-2 text-[11px] font-normal hover:bg-primary/10'
      onClick={onClick}
    >
      <span className='shrink-0'>{label}</span>
      <span className='ml-auto min-w-0 flex-1 truncate text-right text-muted-foreground'>
        {value}
      </span>
      <ChevronRight className='size-3.5 shrink-0 text-muted-foreground' />
    </Button>
  )
}

function SelectorOption<Value extends string>({
  value,
  label,
  detail,
  selected,
  disabled = false,
  onSelect,
}: {
  value: Value
  label: string
  detail: string
  selected: boolean
  disabled?: boolean
  onSelect: (value: Value) => void
}) {
  return (
    <Button
      type='button'
      variant='ghost'
      aria-pressed={selected}
      disabled={disabled}
      className='h-auto min-h-9 justify-start gap-2 rounded-lg px-2 py-1 text-left font-normal hover:bg-primary/10'
      onClick={() => onSelect(value)}
    >
      <span className='min-w-0 flex-1'>
        <span className='block text-[11px]'>{label}</span>
        <span className='block text-[9px] text-muted-foreground'>{detail}</span>
      </span>
      {selected && <Check className='size-3.5 shrink-0 text-primary' />}
    </Button>
  )
}

/** The models to pick from, with the one the preferences hold first when the list lacks it. */
function availableModels(selected: string | null, models: Model[]): Model[] {
  if (!selected || models.some((model) => model.reference === selected)) return models
  const vendor = vendorOf(selected)
  return [
    {
      reference: selected,
      name: selected,
      vendor,
      images: false,
      tools: false,
      context_window: null,
      max_output_tokens: null,
      reasoning: false,
      reasoning_levels: [],
      reasoning_default: null,
      reasoning_source: 'none',
      sampling: {
        mode: 'unknown',
        supported: ['temperature', 'top_p', 'top_k', 'max_tokens'],
        max_temperature: 2,
        default_temperature: null,
        default_top_p: null,
        default_top_k: null,
        default_min_p: null,
        default_repeat_penalty: null,
        default_frequency_penalty: null,
        default_presence_penalty: null,
      },
      safety_filters: [],
      metadata_source: 'catalog',
      kind: null,
      local: vendor === 'koharu' || vendor === 'ollama' || vendor === 'lmstudio',
      input_price: null,
      output_price: null,
      batch_api: {
        supported: false,
        api_name: null,
        discount: null,
        requires_gcs_bucket: false,
        max_requests: null,
        max_input_mb: null,
        unavailable_reason: null,
      },
      auto_batch: {
        provider_label: vendor,
        remote_token_count: false,
        unified_context: true,
        max_images: null,
        max_texts: 120,
        max_request_mb: null,
      },
    },
    ...models,
  ]
}
