'use client'

import { ChevronDown, ChevronRight, RotateCcw } from 'lucide-react'
import { type ReactNode, useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import { ModelPicker } from '@/components/controls/ModelPicker'
import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
} from '@/components/preferences/PreferenceFields'
import { detectors, inpainters, modelName, REASONING, recognizers, vendorOf } from '@/lib/models'
import { useDefaultPrompts } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { languageNames } from '@/lib/translation'
import { vendorName } from '@/lib/vendors'
import type {
  Batching,
  Detector,
  Inpainter,
  Model,
  PipelineConfig,
  Recognizer,
  TranslatorConfig,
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

type StageName = 'detect' | 'recognize' | 'inpaint' | 'translate'

/** The `[pipeline]` stages in the order they run, a section each with its model first: the
 * detector with whether it keeps onomatopoeia, style detection, and its mask dilation and lettering
 * thresholds under Advanced, the recognizer, the inpainter with its prompt, and the translator with
 * its options. */
export function PipelinePreferences({
  value,
  models,
  modelsLoading = false,
  onRefreshModels,
  onChange,
}: {
  value: PipelineConfig
  models: Model[]
  modelsLoading?: boolean
  onRefreshModels?: () => void
  onChange: (value: PipelineConfig) => void
}) {
  const { t } = useTranslation()
  const defaults = useDefaultPrompts().data
  const setSettingsTab = useKoharuStore((state) => state.setSettingsTab)
  const detector = value.detector ?? {}
  const inpainter = value.inpainter ?? {}
  const translator = value.translator ?? {}

  return (
    <PreferencePage
      title={t('settings.pipeline.title')}
      description={t('settings.pipeline.description')}
    >
      <Stage
        stage='detect'
        model={
          <ModelSelect
            stage='detect'
            value={detector.model ?? 'koharu-layout-highres'}
            names={detectors}
            onChange={(model) => onChange({ ...value, detector: { ...detector, model } })}
          />
        }
      >
        <PreferenceRow
          title={t('settings.pipeline.options.onomatopoeia')}
          description={t('settings.pipeline.options.onomatopoeiaDescription')}
        >
          <Switch
            aria-label={t('settings.pipeline.options.onomatopoeia')}
            checked={detector.onomatopoeia ?? false}
            onCheckedChange={(onomatopoeia) =>
              onChange({ ...value, detector: { ...detector, onomatopoeia } })
            }
          />
        </PreferenceRow>
        <PreferenceRow
          title={t('settings.pipeline.options.style')}
          description={t('settings.pipeline.options.styleDescription')}
        >
          <Switch
            aria-label={t('settings.pipeline.options.style')}
            checked={detector.style ?? false}
            onCheckedChange={(style) => onChange({ ...value, detector: { ...detector, style } })}
          />
        </PreferenceRow>
        <Collapsible>
          <CollapsibleTrigger className='group flex w-full items-center gap-1.5 py-3.5 text-[12px] font-medium text-muted-foreground transition-colors outline-none hover:text-foreground focus-visible:text-foreground'>
            <ChevronRight className='size-3.5 shrink-0 transition-transform group-data-[panel-open]:rotate-90' />
            {t('settings.pipeline.advanced')}
          </CollapsibleTrigger>
          <CollapsibleContent className='divide-y divide-border border-t border-border'>
            <PreferenceRow
              title={t('settings.pipeline.options.dilation')}
              description={t('settings.pipeline.options.dilationDescription')}
            >
              {/* As wide as a threshold, which it sits over. */}
              <div className='grid grid-cols-2 gap-2'>
                <NumberField
                  label={t('settings.pipeline.options.dilationPixels')}
                  value={detector.dilation ?? null}
                  min={0}
                  max={255}
                  step={1}
                  integer
                  placeholder={t('model.default')}
                  onChange={(dilation) =>
                    onChange({ ...value, detector: { ...detector, dilation } })
                  }
                />
              </div>
            </PreferenceRow>
            <PreferenceRow title={t('settings.pipeline.thresholds')} align='start'>
              <div className='grid grid-cols-2 gap-2'>
                {(['text', 'onomatopoeia'] as const).map((kind) => (
                  <NumberField
                    key={kind}
                    label={t(`settings.pipeline.options.${kind}Threshold`)}
                    value={detector.thresholds?.[kind] ?? null}
                    min={0}
                    max={1}
                    step={0.05}
                    placeholder={t('model.default')}
                    onChange={(next) =>
                      onChange({
                        ...value,
                        detector: {
                          ...detector,
                          thresholds: { ...detector.thresholds, [kind]: next },
                        },
                      })
                    }
                  />
                ))}
              </div>
            </PreferenceRow>
          </CollapsibleContent>
        </Collapsible>
      </Stage>
      <Stage
        stage='recognize'
        model={
          <ModelSelect
            stage='recognize'
            value={value.recognizer?.model ?? 'hayai-ocr'}
            names={recognizers}
            onChange={(model: Recognizer) => onChange({ ...value, recognizer: { model } })}
          />
        }
      />
      <Stage
        stage='inpaint'
        model={
          <ModelSelect
            stage='inpaint'
            value={inpainter.model ?? 'lama'}
            names={inpainters}
            onChange={(model: Inpainter) =>
              onChange({ ...value, inpainter: { ...inpainter, model } })
            }
          />
        }
      >
        <PreferenceRow
          title={t('settings.pipeline.options.prompt')}
          description={t('settings.pipeline.options.promptDescription')}
          align='start'
        >
          <div className='space-y-1.5'>
            <TextBox
              label={t('settings.pipeline.options.prompt')}
              value={inpainter.prompt ?? defaults?.inpaint ?? ''}
              onChange={(prompt) => onChange({ ...value, inpainter: { ...inpainter, prompt } })}
            />
            {defaults?.inpaint &&
              inpainter.prompt != null &&
              inpainter.prompt.trim() !== defaults.inpaint.trim() && (
                <div className='flex justify-end'>
                  <Button
                    type='button'
                    variant='ghost'
                    size='xs'
                    className='h-5 gap-1 px-1.5 text-[10px] text-muted-foreground hover:text-foreground'
                    onClick={() =>
                      onChange({ ...value, inpainter: { ...inpainter, prompt: defaults.inpaint } })
                    }
                  >
                    <RotateCcw className='size-2.5' />
                    {t('settings.translation.resetPrompt')}
                  </Button>
                </div>
              )}
          </div>
        </PreferenceRow>
      </Stage>
      <Stage
        stage='translate'
        model={
          <TranslatorModel
            value={translator.model ?? ''}
            models={models}
            loading={modelsLoading}
            onOpen={onRefreshModels}
            label={t('settings.pipeline.modelLabel', {
              stage: t('settings.pipeline.stages.translate.title'),
            })}
            onChange={(model) => onChange({ ...value, translator: { ...translator, model } })}
          />
        }
      >
        <TranslatorOptions
          value={translator}
          onOpenAdvanced={() => setSettingsTab('translation')}
          onChange={(next) => onChange({ ...value, translator: next })}
        />
      </Stage>
    </PreferencePage>
  )
}

/** A stage's section: what it does, its model, then its options. */
function Stage({
  stage,
  model,
  children,
}: {
  stage: StageName
  model: ReactNode
  children?: ReactNode
}) {
  const { t } = useTranslation()
  return (
    <PreferenceSection
      title={t(`settings.pipeline.stages.${stage}.title`)}
      description={t(`settings.pipeline.stages.${stage}.description`)}
    >
      <PreferenceRow title={t('settings.pipeline.model')}>{model}</PreferenceRow>
      {children}
    </PreferenceSection>
  )
}

function ModelSelect<Model extends Detector | Recognizer | Inpainter>({
  stage,
  value,
  names,
  onChange,
}: {
  stage: Exclude<StageName, 'translate'>
  value: Model
  names: Record<Model, string>
  onChange: (model: Model) => void
}) {
  const { t } = useTranslation()
  return (
    <Choice
      value={value}
      choices={names}
      label={t('settings.pipeline.modelLabel', {
        stage: t(`settings.pipeline.stages.${stage}.title`),
      })}
      onChange={onChange}
    />
  )
}

/** The translator's model, any provider's, labelled with where it runs. */
function TranslatorModel({
  value,
  models,
  loading = false,
  onOpen,
  label,
  onChange,
}: {
  value: string
  models: Model[]
  loading?: boolean
  onOpen?: () => void
  label: string
  onChange: (model: string) => void
}) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  return (
    <Popover
      open={open}
      onOpenChange={(next) => {
        setOpen(next)
        if (next) onOpen?.()
      }}
    >
      <PopoverTrigger
        type='button'
        aria-label={label}
        className='flex min-h-8 w-full min-w-0 items-center justify-between gap-2 rounded-lg border border-input bg-transparent px-2.5 py-1 text-[11px] transition-colors outline-none hover:bg-foreground/[0.03] focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50'
      >
        <span className='flex min-w-0 flex-1 items-center gap-2 text-left'>
          {value && (
            <Badge variant='outline' className='shrink-0 px-1.5 py-0 text-[9px] font-medium'>
              {vendorName(vendorOf(value), t)}
            </Badge>
          )}
          <span className='min-w-0 wrap-anywhere'>
            {modelName(models, value) || t('inference.noModel')}
          </span>
        </span>
        <ChevronDown className='size-3.5 shrink-0 text-muted-foreground' />
      </PopoverTrigger>
      <PopoverContent
        align='start'
        sideOffset={4}
        className='w-(--anchor-width) min-w-64 gap-0 overflow-hidden p-1'
      >
        <ModelPicker
          value={value}
          models={models}
          loading={loading}
          onSelect={(reference) => {
            onChange(reference)
            setOpen(false)
          }}
        />
      </PopoverContent>
    </Popover>
  )
}

/** The translator's options under `[pipeline.translator]`, as rows of its section: whether the
 * model sees each page, how much it reasons, the target language, and the user's instructions,
 * which Koharu adds to its own fixed system prompt. */
function TranslatorOptions({
  value,
  onOpenAdvanced,
  onChange,
}: {
  value: TranslatorConfig
  onOpenAdvanced: () => void
  onChange: (value: TranslatorConfig) => void
}) {
  const { t, i18n } = useTranslation()
  const languageChoices = useMemo(() => languageNames(i18n.language), [i18n.language])
  const reasoning = value.reasoning ?? 'default'
  const batching: Batching = value.batching ?? { mode: 'single' }
  const customPages = batching.mode === 'custom' ? batching.pages : 4
  const batchChoices = {
    single: t('settings.pipeline.translator.batchModes.single'),
    auto: t('settings.pipeline.translator.batchModes.auto'),
    halving: t('settings.pipeline.translator.batchModes.halving'),
    all: t('settings.pipeline.translator.batchModes.all'),
    custom: t('settings.pipeline.translator.batchModes.custom'),
  } as const
  const setBatchMode = (mode: Batching['mode']) => {
    const next: Batching =
      mode === 'custom' ? { mode: 'custom', pages: Math.max(1, customPages) } : { mode }
    onChange({ ...value, batching: next })
  }

  return (
    <>
      <PreferenceRow
        title={t('settings.pipeline.translator.vision')}
        description={t('settings.pipeline.translator.visionDescription')}
      >
        <Switch
          aria-label={t('settings.pipeline.translator.vision')}
          checked={value.vision ?? false}
          onCheckedChange={(vision) => onChange({ ...value, vision })}
        />
      </PreferenceRow>
      <PreferenceRow
        title={t('settings.pipeline.translator.reasoning')}
        description={t('settings.pipeline.translator.reasoningDescription')}
      >
        <Choice
          value={reasoning}
          choices={Object.fromEntries([
            ['default', t('inference.providerDefault')],
            ...REASONING.map((level) => [level, t(`reasoning.${level}`)]),
          ])}
          label={t('settings.pipeline.translator.reasoning')}
          onChange={(level) =>
            onChange({ ...value, reasoning: level === 'default' ? null : level })
          }
        />
      </PreferenceRow>
      <PreferenceRow
        title={t('settings.pipeline.translator.batching')}
        description={t('settings.pipeline.translator.batchingDescription')}
      >
        <div className='flex flex-col gap-2'>
          <Choice
            value={batching.mode}
            choices={batchChoices}
            label={t('settings.pipeline.translator.batching')}
            onChange={setBatchMode}
          />
          {batching.mode === 'custom' && (
            <NumberField
              label={t('settings.pipeline.translator.batchPages')}
              value={batching.pages}
              min={1}
              max={100}
              step={1}
              integer
              onChange={(pages) =>
                onChange({ ...value, batching: { mode: 'custom', pages: Math.max(1, pages ?? 1) } })
              }
            />
          )}
        </div>
      </PreferenceRow>
      <PreferenceRow
        title={t('model.targetLanguage')}
        description={t('settings.pipeline.translator.targetLanguageDescription')}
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
      >
        <div className='space-y-2'>
          <TextBox
            label={t('settings.pipeline.translator.instructions')}
            value={value.instructions ?? ''}
            onChange={(instructions) => onChange({ ...value, instructions })}
          />
          <div className='flex justify-end'>
            <Button
              type='button'
              variant='link'
              size='xs'
              className='h-auto p-0 text-[11px]'
              onClick={onOpenAdvanced}
            >
              {t('settings.pipeline.translator.moreSettings')}
            </Button>
          </div>
        </div>
      </PreferenceRow>
    </>
  )
}

/** A text box that holds what's typed itself. The preferences show an edit a tick later, and a box
 * waiting for them would put the older text back after each keystroke, ending the input method's
 * composition. */
function TextBox({
  label,
  value,
  onChange,
}: {
  label: string
  value: string
  onChange: (value: string) => void
}) {
  const [draft, setDraft] = useState(value)

  useEffect(() => {
    setDraft(value)
  }, [value])

  return (
    <Textarea
      aria-label={label}
      value={draft}
      className='min-h-28 resize-none text-[12px] leading-5'
      onChange={(event) => {
        setDraft(event.currentTarget.value)
        onChange(event.currentTarget.value)
      }}
    />
  )
}
