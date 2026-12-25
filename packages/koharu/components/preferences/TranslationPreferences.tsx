'use client'

import { ChevronDown, ChevronRight, ListChecks, LoaderCircle, RefreshCw } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import { ModelPicker } from '@/components/controls/ModelPicker'
import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
  ReadOnlyPrompt,
} from '@/components/preferences/PreferenceFields'
import { modelName, REASONING, vendorOf } from '@/lib/models'
import { modelsKey, queryClient, useDefaultPrompts } from '@/lib/queries'
import { languageNames } from '@/lib/translation'
import { vendorName } from '@/lib/vendors'
import {
  commands,
  type Batching,
  type GenerationSettings,
  type Model,
  type SafetyFilter,
  type TranslatorConfig,
} from '@koharu/ipc/protocol'
import { Badge } from '@koharu/ui/components/badge'
import { Button } from '@koharu/ui/components/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@koharu/ui/components/collapsible'
import { Input } from '@koharu/ui/components/input'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { Switch } from '@koharu/ui/components/switch'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'

const ALL_SAFETY_FILTERS: readonly SafetyFilter[] = [
  'default',
  'off',
  'block_only_high',
  'block_medium_and_above',
  'block_low_and_above',
]

const ALL_SAMPLING_PARAMS = [
  'temperature',
  'top_k',
  'top_p',
  'max_tokens',
  'min_p',
  'repeat_penalty',
  'frequency_penalty',
  'presence_penalty',
] as const

const ADVANCED_SAMPLING_KEYS = [
  'min_p',
  'repeat_penalty',
  'frequency_penalty',
  'presence_penalty',
] as const

function upsertModelInCache(updated: Model) {
  queryClient.setQueryData<Model[]>(modelsKey, (previous) => {
    if (!previous) return [updated]
    const index = previous.findIndex((m) => m.reference === updated.reference)
    if (index < 0) return [...previous, updated]
    const next = [...previous]
    next[index] = updated
    return next
  })
}

export function TranslationPreferences({
  value,
  defaults: defaultTranslator,
  models,
  modelsLoading = false,
  vertexBatchBucket = '',
  onVertexBatchBucketChange,
  onRefreshModels,
  onRefreshLiveModels,
  onChange,
  onResetAll,
}: {
  value: TranslatorConfig
  defaults?: TranslatorConfig
  models: Model[]
  modelsLoading?: boolean
  vertexBatchBucket?: string
  onVertexBatchBucketChange?: (bucket: string) => void
  onRefreshModels?: () => void
  onRefreshLiveModels?: () => void | Promise<void>
  onChange: (value: TranslatorConfig) => void
  onResetAll?: () => void
}) {
  const { t, i18n } = useTranslation()
  const [modelOpen, setModelOpen] = useState(false)
  const [checkedModel, setCheckedModel] = useState<Model | null>(null)
  const [checkingLevels, setCheckingLevels] = useState(false)
  const [refreshingLive, setRefreshingLive] = useState(false)
  const [bucketDraft, setBucketDraft] = useState(vertexBatchBucket)
  useEffect(() => {
    setBucketDraft(vertexBatchBucket)
  }, [vertexBatchBucket])
  const defaults = useDefaultPrompts().data

  const modelRef = value.model ?? ''
  const listedModel = useMemo(
    () => models.find((m) => m.reference === modelRef) ?? null,
    [models, modelRef],
  )
  // Drop stale inspected snapshots when switching models or when the parent
  // model list refreshes with a different object (e.g. after updating keys).
  useEffect(() => {
    setCheckedModel((current) => {
      if (!current) return null
      if (current.reference !== modelRef) return null
      if (listedModel && listedModel !== current) return null
      return current
    })
  }, [modelRef, listedModel])

  const selectedModel = useMemo(() => {
    if (checkedModel?.reference === modelRef) return checkedModel
    return listedModel
  }, [listedModel, modelRef, checkedModel])

  // Auto-inspect selected model live when its metadata isn't already live/local
  // so limits, reasoning levels, sampling defaults, and safety filters stay current.
  useEffect(() => {
    if (!modelRef) return
    const existing = models.find((m) => m.reference === modelRef)
    if (existing && (existing.metadata_source === 'live' || existing.metadata_source === 'local')) {
      return
    }
    if (checkedModel?.reference === modelRef) return
    let cancelled = false
    void commands
      .checkModelCapabilities(modelRef)
      .then((info) => {
        if (!cancelled && info) {
          setCheckedModel(info)
          upsertModelInCache(info)
        }
      })
      .catch(() => undefined)
    return () => {
      cancelled = true
    }
  }, [modelRef, models, checkedModel])

  const providerLabel = modelRef ? vendorName(vendorOf(modelRef), t) : t('inference.noModel')
  const providerPlaceholder = t('settings.translation.setByProvider', { provider: providerLabel })
  const generation: GenerationSettings = value.generation ?? {}
  const safety: SafetyFilter = value.safety_filter ?? 'default'
  const reasoning = value.reasoning ?? 'default'
  const batching: Batching = value.batching ?? { mode: 'single' }
  const useBatchApi = value.use_batch_api ?? true
  const batchApiMeta = selectedModel?.batch_api
  const batchApiSupported = Boolean(batchApiMeta?.supported)
  const effectiveBatchApi = batchApiSupported && useBatchApi
  const autoBatchMeta = selectedModel?.auto_batch
  const customPages = batching.mode === 'custom' ? batching.pages : 4
  const languageChoices = useMemo(() => languageNames(i18n.language), [i18n.language])
  const numberFormatter = useMemo(() => new Intl.NumberFormat(i18n.language), [i18n.language])

  const updateGen = (patch: Partial<GenerationSettings>) =>
    onChange({ ...value, generation: { ...generation, ...patch } })

  const checkLevels = async () => {
    if (!modelRef || checkingLevels) return
    setCheckingLevels(true)
    try {
      const info = await commands.checkModelCapabilities(modelRef)
      if (info) {
        setCheckedModel(info)
        upsertModelInCache(info)
      }
    } finally {
      setCheckingLevels(false)
    }
  }

  const triggerLiveRefresh = async () => {
    if (refreshingLive) return
    setRefreshingLive(true)
    try {
      if (onRefreshLiveModels) {
        await onRefreshLiveModels()
      } else {
        onRefreshModels?.()
      }
      if (modelRef) {
        const info = await commands.checkModelCapabilities(modelRef)
        if (info) {
          setCheckedModel(info)
          upsertModelInCache(info)
        }
      }
    } finally {
      setRefreshingLive(false)
    }
  }

  const batchChoices = {
    single: t('settings.pipeline.translator.batchModes.single'),
    auto: t('settings.pipeline.translator.batchModes.auto'),
    halving: t('settings.pipeline.translator.batchModes.halving'),
    all: t('settings.pipeline.translator.batchModes.all'),
    custom: t('settings.pipeline.translator.batchModes.custom'),
  } as const

  const supportedSafetyFilters = useMemo(() => {
    if (!selectedModel) return ALL_SAFETY_FILTERS
    const filtered = selectedModel.safety_filters.filter((level): level is SafetyFilter =>
      (ALL_SAFETY_FILTERS as readonly string[]).includes(level),
    )
    return filtered
  }, [selectedModel])

  const safetySupported = supportedSafetyFilters.length > 0

  const safetyChoices = useMemo(
    () =>
      Object.fromEntries(
        supportedSafetyFilters.map((level) => [
          level,
          t(`settings.translation.safetyLevels.${level}`),
        ]),
      ) as Record<SafetyFilter, string>,
    [supportedSafetyFilters, t],
  )

  const reasoningSupported = selectedModel ? selectedModel.reasoning : true

  const reasoningChoices = useMemo(() => {
    const allowed =
      (selectedModel?.reasoning_source === 'live' ||
        selectedModel?.reasoning_source === 'listed') &&
      selectedModel.reasoning_levels.length > 0
        ? selectedModel.reasoning_levels
        : [...REASONING]
    const defaultLabel = selectedModel?.reasoning_default
      ? t('settings.translation.providerDefaultWithLevel', {
          level: t(`reasoning.${selectedModel.reasoning_default}`, {
            defaultValue: selectedModel.reasoning_default,
          }),
        })
      : t('inference.providerDefault')
    return Object.fromEntries([
      ['default', defaultLabel],
      ...allowed.map((level) => [level, t(`reasoning.${level}`, { defaultValue: level })]),
    ])
  }, [selectedModel, t])

  const samplingMeta = selectedModel?.sampling
  const samplingMode = samplingMeta?.mode ?? 'any'
  const supportedSampling = useMemo(() => {
    if (!samplingMeta) return new Set<string>(ALL_SAMPLING_PARAMS)
    return new Set<string>(samplingMeta.supported)
  }, [samplingMeta])

  const samplingOverridesIgnored = samplingMode === 'never'
  const samplingNeedsReasoningOff = samplingMode === 'reasoning_off' && reasoning !== 'off'
  const hasAdvancedSampling =
    !samplingOverridesIgnored && ADVANCED_SAMPLING_KEYS.some((key) => supportedSampling.has(key))

  const placeholderFor = (defaultVal: number | null | undefined, formatCount = false) => {
    if (defaultVal === null || defaultVal === undefined) return providerPlaceholder
    return t('settings.translation.defaultValue', {
      value: formatCount ? numberFormatter.format(defaultVal) : String(defaultVal),
    })
  }

  const maxOutputCap = selectedModel?.max_output_tokens ?? 131072
  const maxTemperature = samplingMeta?.max_temperature ?? 2

  const metadataBadgeLabel = selectedModel
    ? selectedModel.metadata_source === 'live'
      ? t('settings.translation.liveMetadata')
      : selectedModel.metadata_source === 'local'
        ? t('settings.translation.localMetadata')
        : t('settings.translation.catalogMetadata')
    : null

  const setBatchMode = (mode: Batching['mode']) => {
    const next: Batching =
      mode === 'custom' ? { mode: 'custom', pages: Math.max(1, customPages) } : { mode }
    onChange({ ...value, batching: next })
  }

  const defaultModelRef =
    defaultTranslator && 'model' in defaultTranslator
      ? (defaultTranslator.model ?? '')
      : 'koharu/index-translate-9b'
  const defaultGen: GenerationSettings = defaultTranslator?.generation ?? {}
  const defaultReasoning = defaultTranslator?.reasoning || null
  const defaultSafety: SafetyFilter = defaultTranslator?.safety_filter ?? 'default'
  const defaultVision = defaultTranslator?.vision ?? false
  const defaultUseBatchApi = defaultTranslator?.use_batch_api ?? true
  const defaultBatching: Batching = defaultTranslator?.batching ?? { mode: 'single' }
  const defaultTarget = defaultTranslator?.target ?? 'en'

  const currentReasoning = value.reasoning || null
  const samplingModified =
    (generation.temperature ?? null) !== (defaultGen.temperature ?? null) ||
    (generation.top_k ?? null) !== (defaultGen.top_k ?? null) ||
    (generation.top_p ?? null) !== (defaultGen.top_p ?? null) ||
    (generation.max_tokens ?? null) !== (defaultGen.max_tokens ?? null) ||
    (generation.min_p ?? null) !== (defaultGen.min_p ?? null) ||
    (generation.repeat_penalty ?? null) !== (defaultGen.repeat_penalty ?? null) ||
    (generation.frequency_penalty ?? null) !== (defaultGen.frequency_penalty ?? null) ||
    (generation.presence_penalty ?? null) !== (defaultGen.presence_penalty ?? null)
  const batchApiModified = useBatchApi !== defaultUseBatchApi
  const batchingModified =
    batching.mode !== defaultBatching.mode ||
    (batching.mode === 'custom' &&
      defaultBatching.mode === 'custom' &&
      batching.pages !== defaultBatching.pages)
  const modelModified = modelRef !== defaultModelRef
  const translationModified =
    modelModified ||
    samplingModified ||
    currentReasoning !== defaultReasoning ||
    safety !== defaultSafety ||
    (value.vision ?? false) !== defaultVision ||
    batchApiModified ||
    batchingModified ||
    (value.target ?? 'en') !== defaultTarget

  return (
    <PreferencePage
      title={t('settings.translation.title')}
      description={t('settings.translation.description')}
      onReset={onResetAll}
      resetDisabled={!translationModified}
    >
      <PreferenceSection
        title={t('settings.translation.model')}
        description={t('settings.translation.modelDescription')}
      >
        <PreferenceRow
          title={t('settings.translation.translationModel')}
          description={t('settings.translation.translationModelDescription')}
          onReset={
            modelModified
              ? () => {
                  onChange({ ...value, model: defaultModelRef || undefined })
                  setCheckedModel(null)
                }
              : undefined
          }
        >
          <div className='flex min-w-0 items-center gap-1.5'>
            <Popover
              open={modelOpen}
              onOpenChange={(next) => {
                setModelOpen(next)
                if (next) onRefreshModels?.()
              }}
            >
              <PopoverTrigger
                type='button'
                aria-label={t('settings.translation.translationModel')}
                className='flex min-h-9 min-w-0 flex-1 items-center justify-between gap-2 rounded-lg border border-input bg-transparent px-2.5 py-1 text-[11px] transition-colors outline-none hover:bg-foreground/[0.03] focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50'
              >
                <span className='flex min-w-0 flex-1 items-center gap-2 text-left'>
                  {modelRef && (
                    <Badge
                      variant='outline'
                      className='shrink-0 px-1.5 py-0 text-[9px] font-medium'
                    >
                      {providerLabel}
                    </Badge>
                  )}
                  <span className='min-w-0 truncate'>
                    {modelName(models, modelRef) || t('inference.noModel')}
                  </span>
                </span>
                <ChevronDown className='size-3.5 shrink-0 text-muted-foreground' />
              </PopoverTrigger>
              <PopoverContent
                align='start'
                sideOffset={4}
                className='w-(--anchor-width) min-w-72 gap-0 overflow-hidden p-1'
              >
                <ModelPicker
                  value={modelRef}
                  models={models}
                  loading={modelsLoading || refreshingLive}
                  onSelect={(reference) => {
                    onChange({ ...value, model: reference })
                    setCheckedModel(null)
                    setModelOpen(false)
                  }}
                />
              </PopoverContent>
            </Popover>

            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    type='button'
                    variant='outline'
                    size='icon-sm'
                    className='size-9 shrink-0 rounded-lg'
                    disabled={refreshingLive || modelsLoading}
                    aria-label={t('settings.translation.refreshLiveModels')}
                    onClick={() => void triggerLiveRefresh()}
                  />
                }
              >
                <RefreshCw
                  className={refreshingLive || modelsLoading ? 'size-3.5 animate-spin' : 'size-3.5'}
                />
              </TooltipTrigger>
              <TooltipContent side='top'>
                {t('settings.translation.refreshLiveModels')}
              </TooltipContent>
            </Tooltip>
          </div>
        </PreferenceRow>
      </PreferenceSection>

      <PreferenceSection
        title={t('settings.translation.generation')}
        description={t('settings.translation.generationDescription')}
      >
        <PreferenceRow
          title={t('settings.translation.sampling')}
          description={
            samplingOverridesIgnored
              ? t('settings.translation.samplingUnsupported')
              : samplingNeedsReasoningOff
                ? t('settings.translation.samplingReasoningOffHint')
                : t('settings.translation.samplingDescription')
          }
          align='start'
          onReset={
            samplingModified ? () => onChange({ ...value, generation: undefined }) : undefined
          }
        >
          <div className='space-y-2'>
            <div className='grid grid-cols-2 gap-2'>
              {!samplingOverridesIgnored && supportedSampling.has('temperature') && (
                <NumberField
                  label={t('settings.translation.temperature')}
                  value={generation.temperature ?? null}
                  min={0}
                  max={maxTemperature}
                  step={0.1}
                  placeholder={placeholderFor(samplingMeta?.default_temperature)}
                  onChange={(temperature) => updateGen({ temperature })}
                />
              )}
              {!samplingOverridesIgnored && supportedSampling.has('top_k') && (
                <NumberField
                  label={t('settings.translation.topK')}
                  value={generation.top_k ?? null}
                  min={1}
                  max={500}
                  step={1}
                  integer
                  placeholder={placeholderFor(samplingMeta?.default_top_k)}
                  onChange={(top_k) => updateGen({ top_k })}
                />
              )}
              {!samplingOverridesIgnored && supportedSampling.has('top_p') && (
                <NumberField
                  label={t('settings.translation.topP')}
                  value={generation.top_p ?? null}
                  min={0}
                  max={1}
                  step={0.05}
                  placeholder={placeholderFor(samplingMeta?.default_top_p)}
                  onChange={(top_p) => updateGen({ top_p })}
                />
              )}
              {supportedSampling.has('max_tokens') && (
                <NumberField
                  label={t('settings.translation.maxTokensPerPage')}
                  value={generation.max_tokens ?? null}
                  min={64}
                  max={maxOutputCap}
                  step={256}
                  integer
                  placeholder={placeholderFor(selectedModel?.max_output_tokens, true)}
                  onChange={(max_tokens) => updateGen({ max_tokens })}
                />
              )}
            </div>

            {hasAdvancedSampling && (
              <Collapsible>
                <CollapsibleTrigger className='group flex items-center gap-1 pt-1 text-[10px] font-medium text-muted-foreground transition-colors hover:text-foreground'>
                  <ChevronRight className='size-3 transition-transform group-data-[panel-open]:rotate-90' />
                  {t('settings.translation.advancedSampling')}
                </CollapsibleTrigger>
                <CollapsibleContent className='pt-2'>
                  <div className='grid grid-cols-2 gap-2'>
                    {supportedSampling.has('min_p') && (
                      <NumberField
                        label={t('settings.translation.minP')}
                        value={generation.min_p ?? null}
                        min={0}
                        max={1}
                        step={0.01}
                        placeholder={placeholderFor(samplingMeta?.default_min_p)}
                        onChange={(min_p) => updateGen({ min_p })}
                      />
                    )}
                    {supportedSampling.has('repeat_penalty') && (
                      <NumberField
                        label={t('settings.translation.repeatPenalty')}
                        value={generation.repeat_penalty ?? null}
                        min={0.1}
                        max={3}
                        step={0.05}
                        placeholder={placeholderFor(samplingMeta?.default_repeat_penalty)}
                        onChange={(repeat_penalty) => updateGen({ repeat_penalty })}
                      />
                    )}
                    {supportedSampling.has('frequency_penalty') && (
                      <NumberField
                        label={t('settings.translation.frequencyPenalty')}
                        value={generation.frequency_penalty ?? null}
                        min={-2}
                        max={2}
                        step={0.1}
                        placeholder={placeholderFor(samplingMeta?.default_frequency_penalty)}
                        onChange={(frequency_penalty) => updateGen({ frequency_penalty })}
                      />
                    )}
                    {supportedSampling.has('presence_penalty') && (
                      <NumberField
                        label={t('settings.translation.presencePenalty')}
                        value={generation.presence_penalty ?? null}
                        min={-2}
                        max={2}
                        step={0.1}
                        placeholder={placeholderFor(samplingMeta?.default_presence_penalty)}
                        onChange={(presence_penalty) => updateGen({ presence_penalty })}
                      />
                    )}
                  </div>
                </CollapsibleContent>
              </Collapsible>
            )}
          </div>
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.limits')}
          description={t('settings.translation.limitsDescription')}
        >
          <div className='flex items-start justify-between gap-2'>
            <div className='space-y-0.5 text-[11px] tabular-nums'>
              <p className='text-foreground'>
                {selectedModel?.context_window
                  ? t('settings.translation.contextTokens', {
                      count: numberFormatter.format(selectedModel.context_window),
                    })
                  : t('settings.translation.contextUnknown')}
              </p>
              <p className='text-muted-foreground'>
                {selectedModel?.max_output_tokens
                  ? t('settings.translation.outputTokens', {
                      count: numberFormatter.format(selectedModel.max_output_tokens),
                    })
                  : t('settings.translation.outputUnknown')}
              </p>
            </div>
            {metadataBadgeLabel && (
              <Badge variant='outline' className='shrink-0 px-1.5 py-0 text-[9px] font-medium'>
                {metadataBadgeLabel}
              </Badge>
            )}
          </div>
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.pipeline.translator.reasoning')}
          description={
            !reasoningSupported
              ? t('settings.translation.reasoningUnsupported')
              : selectedModel?.reasoning_source === 'live' &&
                  selectedModel.reasoning_levels.length > 0
                ? t('settings.translation.reasoningFromLive', {
                    levels: selectedModel.reasoning_levels.join(', '),
                  })
                : selectedModel?.reasoning_source === 'listed' &&
                    selectedModel.reasoning_levels.length > 0
                  ? t('settings.translation.reasoningFromCatalog', {
                      levels: selectedModel.reasoning_levels.join(', '),
                    })
                  : t('settings.pipeline.translator.reasoningDescription')
          }
          align='start'
          onReset={
            currentReasoning !== defaultReasoning
              ? () => onChange({ ...value, reasoning: defaultReasoning })
              : undefined
          }
        >
          <div className='space-y-2'>
            {reasoningSupported ? (
              <Choice
                value={reasoning in reasoningChoices ? reasoning : 'default'}
                choices={reasoningChoices}
                label={t('settings.pipeline.translator.reasoning')}
                onChange={(level) =>
                  onChange({ ...value, reasoning: level === 'default' ? null : level })
                }
              />
            ) : (
              <p className='py-1 text-[11px] text-muted-foreground'>
                {t('settings.translation.reasoningUnsupported')}
              </p>
            )}
            <Button
              type='button'
              variant='outline'
              size='xs'
              className='h-6 gap-1.5 text-[10px]'
              disabled={!modelRef || checkingLevels}
              onClick={() => void checkLevels()}
            >
              {checkingLevels ? (
                <LoaderCircle className='size-3 animate-spin' />
              ) : (
                <ListChecks className='size-3' />
              )}
              {t('settings.translation.checkLevels')}
            </Button>
          </div>
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.safetyFilter')}
          description={t('settings.translation.safetyFilterDescription')}
          onReset={
            safety !== defaultSafety
              ? () => onChange({ ...value, safety_filter: defaultSafety })
              : undefined
          }
        >
          {safetySupported ? (
            <Choice
              value={safety in safetyChoices ? safety : 'default'}
              choices={safetyChoices}
              label={t('settings.translation.safetyFilter')}
              onChange={(safety_filter) => onChange({ ...value, safety_filter })}
            />
          ) : (
            <p className='text-[11px] text-muted-foreground'>
              {t('settings.translation.safetyFilterUnsupported', { provider: providerLabel })}
            </p>
          )}
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.pipeline.translator.vision')}
          description={t('settings.pipeline.translator.visionDescription')}
          onReset={
            (value.vision ?? false) !== defaultVision
              ? () => onChange({ ...value, vision: defaultVision })
              : undefined
          }
        >
          <Switch
            aria-label={t('settings.pipeline.translator.vision')}
            checked={value.vision ?? false}
            onCheckedChange={(vision) => onChange({ ...value, vision })}
          />
        </PreferenceRow>
      </PreferenceSection>

      <PreferenceSection
        title={t('settings.translation.batching')}
        description={t('settings.translation.batchingDescription')}
      >
        <div
          className={!batchApiSupported ? 'opacity-50' : undefined}
          aria-disabled={!batchApiSupported || undefined}
        >
          <PreferenceRow
            title={
              <span className='inline-flex flex-wrap items-center gap-1.5'>
                <span>{t('settings.translation.officialBatchApi')}</span>
                {batchApiSupported && batchApiMeta?.api_name && (
                  <Badge variant='secondary' className='h-4 px-1.5 text-[9px] font-medium'>
                    {batchApiMeta.api_name}
                  </Badge>
                )}
                {batchApiSupported && batchApiMeta?.discount && (
                  <Badge variant='outline' className='h-4 px-1.5 text-[9px] font-medium'>
                    {batchApiMeta.discount}
                  </Badge>
                )}
              </span>
            }
            description={
              batchApiSupported
                ? [
                    t('settings.translation.officialBatchApiActiveDescription', {
                      api: batchApiMeta?.api_name ?? t('settings.translation.officialBatchApi'),
                    }),
                    batchApiMeta?.max_requests
                      ? t('settings.translation.batchApiMaxRequests', {
                          count: numberFormatter.format(batchApiMeta.max_requests),
                        })
                      : null,
                    batchApiMeta?.max_input_mb
                      ? t('settings.translation.batchApiMaxInputMb', {
                          mb: numberFormatter.format(batchApiMeta.max_input_mb),
                        })
                      : null,
                  ]
                    .filter(Boolean)
                    .join(' · ')
                : (batchApiMeta?.unavailable_reason ??
                  t('settings.translation.officialBatchApiUnsupported', {
                    provider: providerLabel,
                  }))
            }
            onReset={
              batchApiSupported && batchApiModified
                ? () => onChange({ ...value, use_batch_api: defaultUseBatchApi })
                : undefined
            }
          >
            <Switch
              aria-label={t('settings.translation.officialBatchApi')}
              checked={effectiveBatchApi}
              disabled={!batchApiSupported}
              onCheckedChange={(next) => onChange({ ...value, use_batch_api: next })}
            />
          </PreferenceRow>
        </div>

        {effectiveBatchApi && batchApiMeta?.requires_gcs_bucket && (
          <PreferenceRow
            title={t('settings.translation.vertexBatchBucket')}
            description={t('settings.translation.vertexBatchBucketDescription')}
            align='start'
            onReset={
              vertexBatchBucket.trim()
                ? () => {
                    setBucketDraft('')
                    onVertexBatchBucketChange?.('')
                  }
                : undefined
            }
          >
            <Input
              aria-label={t('settings.translation.vertexBatchBucket')}
              value={bucketDraft}
              placeholder={t('settings.providers.batchBucketPlaceholder')}
              className='h-8 text-[11px]'
              onChange={(event) => setBucketDraft(event.target.value)}
              onBlur={() => {
                const trimmed = bucketDraft.trim()
                setBucketDraft(trimmed)
                if (trimmed !== vertexBatchBucket) onVertexBatchBucketChange?.(trimmed)
              }}
              onKeyDown={(event) => {
                if (event.key === 'Enter') {
                  const trimmed = bucketDraft.trim()
                  setBucketDraft(trimmed)
                  if (trimmed !== vertexBatchBucket) onVertexBatchBucketChange?.(trimmed)
                }
              }}
            />
          </PreferenceRow>
        )}

        <div
          className={effectiveBatchApi ? 'pointer-events-none opacity-50 select-none' : undefined}
          aria-disabled={effectiveBatchApi || undefined}
        >
          <PreferenceRow
            title={t('settings.translation.batchingMode')}
            description={
              effectiveBatchApi
                ? t('settings.translation.batchingModeDisabledByBatchApi', {
                    api: batchApiMeta?.api_name ?? t('settings.translation.officialBatchApi'),
                  })
                : batching.mode === 'auto' && autoBatchMeta?.provider_label
                  ? [
                      t('settings.translation.autoBatchDetected', {
                        provider: autoBatchMeta.provider_label,
                      }),
                      autoBatchMeta.remote_token_count
                        ? t('settings.translation.autoBatchLiveTokenCount')
                        : null,
                      autoBatchMeta.max_images != null
                        ? t('settings.translation.autoBatchMaxImages', {
                            count: numberFormatter.format(autoBatchMeta.max_images),
                          })
                        : null,
                      t('settings.translation.autoBatchMaxTexts', {
                        count: numberFormatter.format(autoBatchMeta.max_texts),
                      }),
                      autoBatchMeta.max_request_mb != null
                        ? t('settings.translation.autoBatchMaxPayloadMb', {
                            mb: numberFormatter.format(autoBatchMeta.max_request_mb),
                          })
                        : null,
                    ]
                      .filter(Boolean)
                      .join(' · ')
                  : t(`settings.translation.batchingModeDescriptions.${batching.mode}`)
            }
            onReset={
              !effectiveBatchApi && batchingModified
                ? () => onChange({ ...value, batching: defaultBatching })
                : undefined
            }
          >
            <Choice
              value={batching.mode}
              choices={batchChoices}
              disabled={effectiveBatchApi}
              label={t('settings.translation.batchingMode')}
              onChange={setBatchMode}
            />
          </PreferenceRow>
          {batching.mode === 'custom' && (
            <PreferenceRow title={t('settings.pipeline.translator.batchPages')}>
              <NumberField
                label={t('settings.pipeline.translator.batchPages')}
                value={batching.pages}
                min={1}
                max={100}
                step={1}
                integer
                disabled={effectiveBatchApi}
                onChange={(pages) =>
                  onChange({
                    ...value,
                    batching: { mode: 'custom', pages: Math.max(1, pages ?? 1) },
                  })
                }
              />
            </PreferenceRow>
          )}
        </div>
      </PreferenceSection>

      <PreferenceSection
        title={t('settings.translation.prompts')}
        description={t('settings.translation.promptsDescription')}
      >
        <PreferenceRow
          title={t('model.targetLanguage')}
          description={t('settings.pipeline.translator.targetLanguageDescription')}
          onReset={
            (value.target ?? 'en') !== defaultTarget
              ? () => onChange({ ...value, target: defaultTarget })
              : undefined
          }
        >
          <Choice
            value={value.target ?? 'en'}
            choices={languageChoices}
            label={t('model.targetLanguage')}
            onChange={(target) => onChange({ ...value, target })}
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.systemPrompt')}
          description={t('settings.translation.systemPromptDescription')}
          align='start'
        >
          <ReadOnlyPrompt
            label={t('settings.translation.systemPrompt')}
            value={defaults?.translate_system ?? ''}
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.batchSystemPrompt')}
          description={t('settings.translation.batchSystemPromptDescription')}
          align='start'
        >
          <ReadOnlyPrompt
            label={t('settings.translation.batchSystemPrompt')}
            value={defaults?.translate_batch_system ?? ''}
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.agentSystemPrompt')}
          description={t('settings.translation.agentSystemPromptDescription')}
          align='start'
        >
          <ReadOnlyPrompt
            label={t('settings.translation.agentSystemPrompt')}
            value={defaults?.agent_system ?? ''}
          />
        </PreferenceRow>
      </PreferenceSection>
    </PreferencePage>
  )
}
