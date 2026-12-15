'use client'

import { ChevronDown, ChevronRight, ListChecks, LoaderCircle, RotateCcw } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import { ModelPicker } from '@/components/controls/ModelPicker'
import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
} from '@/components/preferences/PreferenceFields'
import { modelName, REASONING, vendorOf } from '@/lib/models'
import { useDefaultPrompts } from '@/lib/queries'
import { languageNames } from '@/lib/translation'
import { vendorName } from '@/lib/vendors'
import {
  commands,
  type AgentConfig,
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
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { Switch } from '@koharu/ui/components/switch'
import { Textarea } from '@koharu/ui/components/textarea'

const SAFETY_FILTERS: readonly SafetyFilter[] = [
  'default',
  'off',
  'block_only_high',
  'block_medium_and_above',
  'block_low_and_above',
]

export function TranslationPreferences({
  value,
  agent,
  defaults: defaultTranslator,
  agentDefaults: defaultAgent,
  models,
  modelsLoading = false,
  onRefreshModels,
  onChange,
  onAgentChange,
  onResetAll,
}: {
  value: TranslatorConfig
  agent: AgentConfig
  defaults?: TranslatorConfig
  agentDefaults?: AgentConfig
  models: Model[]
  modelsLoading?: boolean
  onRefreshModels?: () => void
  onChange: (value: TranslatorConfig) => void
  onAgentChange: (value: AgentConfig) => void
  onResetAll?: () => void
}) {
  const { t, i18n } = useTranslation()
  const [modelOpen, setModelOpen] = useState(false)
  const [checkedModel, setCheckedModel] = useState<Model | null>(null)
  const [checkingLevels, setCheckingLevels] = useState(false)
  const defaults = useDefaultPrompts().data

  const modelRef = value.model ?? ''
  const selectedModel = useMemo(
    () =>
      models.find((m) => m.reference === modelRef) ??
      (checkedModel?.reference === modelRef ? checkedModel : null),
    [models, modelRef, checkedModel],
  )
  const providerLabel = modelRef ? vendorName(vendorOf(modelRef), t) : t('inference.noModel')
  const providerPlaceholder = t('settings.translation.setByProvider', { provider: providerLabel })
  const generation: GenerationSettings = value.generation ?? {}
  const safety: SafetyFilter = value.safety_filter ?? 'default'
  const reasoning = value.reasoning ?? 'default'
  const batching: Batching = value.batching ?? { mode: 'single' }
  const customPages = batching.mode === 'custom' ? batching.pages : 4
  const languageChoices = useMemo(() => languageNames(i18n.language), [i18n.language])

  const updateGen = (patch: Partial<GenerationSettings>) =>
    onChange({ ...value, generation: { ...generation, ...patch } })

  const checkLevels = async () => {
    if (!modelRef || checkingLevels) return
    setCheckingLevels(true)
    try {
      const info = await commands.checkModelCapabilities(modelRef)
      if (info) setCheckedModel(info)
    } finally {
      setCheckingLevels(false)
    }
  }

  const batchChoices = {
    single: t('settings.pipeline.translator.batchModes.single'),
    auto: t('settings.pipeline.translator.batchModes.auto'),
    halving: t('settings.pipeline.translator.batchModes.halving'),
    all: t('settings.pipeline.translator.batchModes.all'),
    custom: t('settings.pipeline.translator.batchModes.custom'),
  } as const

  const safetyChoices = Object.fromEntries(
    SAFETY_FILTERS.map((level) => [level, t(`settings.translation.safetyLevels.${level}`)]),
  ) as Record<SafetyFilter, string>

  const reasoningChoices = useMemo(() => {
    const allowed =
      selectedModel?.reasoning_source === 'listed' && selectedModel.reasoning_levels.length > 0
        ? selectedModel.reasoning_levels
        : [...REASONING]
    return Object.fromEntries([
      ['default', t('inference.providerDefault')],
      ...allowed.map((level) => [level, t(`reasoning.${level}`, { defaultValue: level })]),
    ])
  }, [selectedModel, t])

  const setBatchMode = (mode: Batching['mode']) => {
    const next: Batching =
      mode === 'custom' ? { mode: 'custom', pages: Math.max(1, customPages) } : { mode }
    onChange({ ...value, batching: next })
  }

  const numberFormatter = useMemo(() => new Intl.NumberFormat(i18n.language), [i18n.language])

  const defaultModelRef = defaultTranslator?.model ?? ''
  const defaultReasoning = defaultTranslator?.reasoning ?? null
  const defaultSafety: SafetyFilter = defaultTranslator?.safety_filter ?? 'default'
  const defaultVision = defaultTranslator?.vision ?? false
  const defaultBatching: Batching = defaultTranslator?.batching ?? { mode: 'single' }
  const defaultTarget = defaultTranslator?.target ?? 'en'
  const defaultInstructions = defaultTranslator?.instructions ?? ''
  const defaultAgentInstructions = defaultAgent?.instructions ?? ''

  const samplingModified =
    generation.temperature != null ||
    generation.top_k != null ||
    generation.top_p != null ||
    generation.max_tokens != null ||
    generation.min_p != null ||
    generation.repeat_penalty != null ||
    generation.frequency_penalty != null ||
    generation.presence_penalty != null
  const batchingModified = JSON.stringify(batching) !== JSON.stringify(defaultBatching)
  const translationModified =
    modelRef !== defaultModelRef ||
    samplingModified ||
    (value.reasoning ?? null) !== defaultReasoning ||
    safety !== defaultSafety ||
    (value.vision ?? false) !== defaultVision ||
    batchingModified ||
    (value.target ?? 'en') !== defaultTarget ||
    (value.instructions ?? '') !== defaultInstructions ||
    Boolean(value.system_prompt?.trim()) ||
    Boolean(value.batch_system_prompt?.trim()) ||
    Boolean(agent.system_prompt?.trim()) ||
    (agent.instructions ?? '') !== defaultAgentInstructions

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
            modelRef !== defaultModelRef
              ? () => {
                  onChange({ ...value, model: defaultTranslator?.model ?? undefined })
                  setCheckedModel(null)
                }
              : undefined
          }
        >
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
              className='flex min-h-9 w-full min-w-0 items-center justify-between gap-2 rounded-lg border border-input bg-transparent px-2.5 py-1 text-[11px] transition-colors outline-none hover:bg-foreground/[0.03] focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50'
            >
              <span className='flex min-w-0 flex-1 items-center gap-2 text-left'>
                {modelRef && (
                  <Badge variant='outline' className='shrink-0 px-1.5 py-0 text-[9px] font-medium'>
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
                loading={modelsLoading}
                onSelect={(reference) => {
                  onChange({ ...value, model: reference })
                  setCheckedModel(null)
                  setModelOpen(false)
                }}
              />
            </PopoverContent>
          </Popover>
        </PreferenceRow>
      </PreferenceSection>

      <PreferenceSection
        title={t('settings.translation.generation')}
        description={t('settings.translation.generationDescription')}
      >
        <PreferenceRow
          title={t('settings.translation.sampling')}
          description={t('settings.translation.samplingDescription')}
          align='start'
          onReset={
            samplingModified ? () => onChange({ ...value, generation: undefined }) : undefined
          }
        >
          <div className='space-y-2'>
            <div className='grid grid-cols-2 gap-2'>
              <NumberField
                label={t('settings.translation.temperature')}
                value={generation.temperature ?? null}
                min={0}
                max={2}
                step={0.1}
                placeholder={providerPlaceholder}
                onChange={(temperature) => updateGen({ temperature })}
              />
              <NumberField
                label={t('settings.translation.topK')}
                value={generation.top_k ?? null}
                min={1}
                max={500}
                step={1}
                integer
                placeholder={providerPlaceholder}
                onChange={(top_k) => updateGen({ top_k })}
              />
              <NumberField
                label={t('settings.translation.topP')}
                value={generation.top_p ?? null}
                min={0}
                max={1}
                step={0.05}
                placeholder={providerPlaceholder}
                onChange={(top_p) => updateGen({ top_p })}
              />
              <NumberField
                label={t('settings.translation.maxTokensPerPage')}
                value={generation.max_tokens ?? null}
                min={64}
                max={131072}
                step={256}
                integer
                placeholder={providerPlaceholder}
                onChange={(max_tokens) => updateGen({ max_tokens })}
              />
            </div>

            <Collapsible>
              <CollapsibleTrigger className='group flex items-center gap-1 pt-1 text-[10px] font-medium text-muted-foreground transition-colors hover:text-foreground'>
                <ChevronRight className='size-3 transition-transform group-data-[panel-open]:rotate-90' />
                {t('settings.translation.advancedSampling')}
              </CollapsibleTrigger>
              <CollapsibleContent className='pt-2'>
                <div className='grid grid-cols-2 gap-2'>
                  <NumberField
                    label={t('settings.translation.minP')}
                    value={generation.min_p ?? null}
                    min={0}
                    max={1}
                    step={0.01}
                    placeholder={providerPlaceholder}
                    onChange={(min_p) => updateGen({ min_p })}
                  />
                  <NumberField
                    label={t('settings.translation.repeatPenalty')}
                    value={generation.repeat_penalty ?? null}
                    min={0.1}
                    max={3}
                    step={0.05}
                    placeholder={providerPlaceholder}
                    onChange={(repeat_penalty) => updateGen({ repeat_penalty })}
                  />
                  <NumberField
                    label={t('settings.translation.frequencyPenalty')}
                    value={generation.frequency_penalty ?? null}
                    min={-2}
                    max={2}
                    step={0.1}
                    placeholder={providerPlaceholder}
                    onChange={(frequency_penalty) => updateGen({ frequency_penalty })}
                  />
                  <NumberField
                    label={t('settings.translation.presencePenalty')}
                    value={generation.presence_penalty ?? null}
                    min={-2}
                    max={2}
                    step={0.1}
                    placeholder={providerPlaceholder}
                    onChange={(presence_penalty) => updateGen({ presence_penalty })}
                  />
                </div>
              </CollapsibleContent>
            </Collapsible>
          </div>
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.limits')}
          description={t('settings.translation.limitsDescription')}
        >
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
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.pipeline.translator.reasoning')}
          description={
            selectedModel?.reasoning_source === 'listed'
              ? t('settings.translation.reasoningFromCatalog', {
                  levels: selectedModel.reasoning_levels.join(', '),
                })
              : t('settings.pipeline.translator.reasoningDescription')
          }
          align='start'
          onReset={
            (value.reasoning ?? null) !== defaultReasoning
              ? () => onChange({ ...value, reasoning: defaultReasoning })
              : undefined
          }
        >
          <div className='space-y-2'>
            <Choice
              value={reasoning in reasoningChoices ? reasoning : 'default'}
              choices={reasoningChoices}
              label={t('settings.pipeline.translator.reasoning')}
              onChange={(level) =>
                onChange({ ...value, reasoning: level === 'default' ? null : level })
              }
            />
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
          <Choice
            value={safety}
            choices={safetyChoices}
            label={t('settings.translation.safetyFilter')}
            onChange={(safety_filter) => onChange({ ...value, safety_filter })}
          />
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
        <PreferenceRow
          title={t('settings.translation.batchingMode')}
          description={t(`settings.translation.batchingModeDescriptions.${batching.mode}`)}
          onReset={
            batchingModified ? () => onChange({ ...value, batching: defaultBatching }) : undefined
          }
        >
          <Choice
            value={batching.mode}
            choices={batchChoices}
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
              onChange={(pages) =>
                onChange({
                  ...value,
                  batching: { mode: 'custom', pages: Math.max(1, pages ?? 1) },
                })
              }
            />
          </PreferenceRow>
        )}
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
          title={t('settings.pipeline.translator.instructions')}
          description={t('settings.pipeline.translator.instructionsDescription')}
          align='start'
          onReset={
            (value.instructions ?? '') !== defaultInstructions
              ? () => onChange({ ...value, instructions: defaultInstructions || undefined })
              : undefined
          }
        >
          <PromptEditor
            label={t('settings.pipeline.translator.instructions')}
            value={value.instructions ?? ''}
            placeholder={t('settings.translation.instructionsPlaceholder')}
            onChange={(instructions) => onChange({ ...value, instructions })}
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.systemPrompt')}
          description={t('settings.translation.systemPromptDescription')}
          align='start'
          onReset={
            value.system_prompt?.trim()
              ? () => onChange({ ...value, system_prompt: null })
              : undefined
          }
        >
          <PromptEditor
            label={t('settings.translation.systemPrompt')}
            value={value.system_prompt ?? defaults?.translate_system ?? ''}
            isCustomized={Boolean(value.system_prompt?.trim())}
            onReset={() => onChange({ ...value, system_prompt: null })}
            onChange={(next) =>
              onChange({
                ...value,
                system_prompt:
                  next.trim() === (defaults?.translate_system ?? '').trim() ? null : next,
              })
            }
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.batchSystemPrompt')}
          description={t('settings.translation.batchSystemPromptDescription')}
          align='start'
          onReset={
            value.batch_system_prompt?.trim()
              ? () => onChange({ ...value, batch_system_prompt: null })
              : undefined
          }
        >
          <PromptEditor
            label={t('settings.translation.batchSystemPrompt')}
            value={value.batch_system_prompt ?? defaults?.translate_batch_system ?? ''}
            isCustomized={Boolean(value.batch_system_prompt?.trim())}
            onReset={() => onChange({ ...value, batch_system_prompt: null })}
            onChange={(next) =>
              onChange({
                ...value,
                batch_system_prompt:
                  next.trim() === (defaults?.translate_batch_system ?? '').trim() ? null : next,
              })
            }
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.agentSystemPrompt')}
          description={t('settings.translation.agentSystemPromptDescription')}
          align='start'
          onReset={
            agent.system_prompt?.trim()
              ? () => onAgentChange({ ...agent, system_prompt: null })
              : undefined
          }
        >
          <PromptEditor
            label={t('settings.translation.agentSystemPrompt')}
            value={agent.system_prompt ?? defaults?.agent_system ?? ''}
            isCustomized={Boolean(agent.system_prompt?.trim())}
            onReset={() => onAgentChange({ ...agent, system_prompt: null })}
            onChange={(next) =>
              onAgentChange({
                ...agent,
                system_prompt: next.trim() === (defaults?.agent_system ?? '').trim() ? null : next,
              })
            }
          />
        </PreferenceRow>

        <PreferenceRow
          title={t('settings.translation.agentInstructions')}
          description={t('settings.translation.agentInstructionsDescription')}
          align='start'
          onReset={
            (agent.instructions ?? '') !== defaultAgentInstructions
              ? () =>
                  onAgentChange({
                    ...agent,
                    instructions: defaultAgentInstructions || undefined,
                  })
              : undefined
          }
        >
          <PromptEditor
            label={t('settings.translation.agentInstructions')}
            value={agent.instructions ?? ''}
            placeholder={t('settings.translation.agentInstructionsPlaceholder')}
            onChange={(instructions) => onAgentChange({ ...agent, instructions })}
          />
        </PreferenceRow>
      </PreferenceSection>
    </PreferencePage>
  )
}

function PromptEditor({
  label,
  value,
  placeholder,
  isCustomized = false,
  onReset,
  onChange,
}: {
  label: string
  value: string
  placeholder?: string
  isCustomized?: boolean
  onReset?: () => void
  onChange: (value: string) => void
}) {
  const { t } = useTranslation()
  const [draft, setDraft] = useState(value)

  useEffect(() => {
    setDraft(value)
  }, [value])

  return (
    <div className='space-y-1.5'>
      <Textarea
        aria-label={label}
        value={draft}
        placeholder={placeholder}
        className='min-h-24 resize-y text-[11px] leading-5'
        onChange={(event) => {
          setDraft(event.currentTarget.value)
          onChange(event.currentTarget.value)
        }}
      />
      {isCustomized && onReset && (
        <div className='flex justify-end'>
          <Button
            type='button'
            variant='ghost'
            size='xs'
            className='h-5 gap-1 px-1.5 text-[10px] text-muted-foreground hover:text-foreground'
            onClick={onReset}
          >
            <RotateCcw className='size-2.5' />
            {t('settings.translation.resetPrompt')}
          </Button>
        </div>
      )}
    </div>
  )
}
