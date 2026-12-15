'use client'

import { ArrowRight, ChevronDown, ChevronRight, RotateCcw } from 'lucide-react'
import { type ReactNode, useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import { ModelPicker } from '@/components/controls/ModelPicker'
import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
} from '@/components/preferences/PreferenceFields'
import { detectors, inpainters, modelName, recognizers, vendorOf } from '@/lib/models'
import { useDefaultPrompts } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { vendorName } from '@/lib/vendors'
import type { Detector, Inpainter, Model, PipelineConfig, Recognizer } from '@koharu/ipc/protocol'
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
 * thresholds under Advanced, the recognizer, the inpainter with its prompt, and the translator
 * model (with detailed translation options on the Translation tab). */
export function PipelinePreferences({
  value,
  defaults: defaultPipeline,
  models,
  modelsLoading = false,
  onRefreshModels,
  onChange,
}: {
  value: PipelineConfig
  defaults?: PipelineConfig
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

  const defaultDetectorModel = defaultPipeline?.detector?.model ?? 'koharu-layout-highres'
  const defaultOnomatopoeia = defaultPipeline?.detector?.onomatopoeia ?? false
  const defaultStyle = defaultPipeline?.detector?.style ?? false
  const defaultDilation = defaultPipeline?.detector?.dilation ?? null
  const defaultTextThreshold = defaultPipeline?.detector?.thresholds?.text ?? null
  const defaultOnoThreshold = defaultPipeline?.detector?.thresholds?.onomatopoeia ?? null
  const defaultRecognizerModel = defaultPipeline?.recognizer?.model ?? 'hayai-ocr'
  const defaultInpainterModel = defaultPipeline?.inpainter?.model ?? 'lama'
  const defaultTranslatorModel = defaultPipeline?.translator?.model ?? ''

  const inpaintPromptCustomized = Boolean(
    defaults?.inpaint &&
    inpainter.prompt != null &&
    inpainter.prompt.trim() !== defaults.inpaint.trim(),
  )
  const thresholdsModified =
    (detector.thresholds?.text ?? null) !== defaultTextThreshold ||
    (detector.thresholds?.onomatopoeia ?? null) !== defaultOnoThreshold
  const pipelineModified =
    (detector.model ?? defaultDetectorModel) !== defaultDetectorModel ||
    (detector.onomatopoeia ?? false) !== defaultOnomatopoeia ||
    (detector.style ?? false) !== defaultStyle ||
    (detector.dilation ?? null) !== defaultDilation ||
    thresholdsModified ||
    (value.recognizer?.model ?? defaultRecognizerModel) !== defaultRecognizerModel ||
    (inpainter.model ?? defaultInpainterModel) !== defaultInpainterModel ||
    inpaintPromptCustomized ||
    (translator.model ?? '') !== defaultTranslatorModel

  const resetPipeline = () =>
    onChange({
      ...value,
      detector: defaultPipeline?.detector ?? {
        model: defaultDetectorModel,
        onomatopoeia: defaultOnomatopoeia,
        style: defaultStyle,
        dilation: defaultDilation,
        thresholds: undefined,
      },
      recognizer: defaultPipeline?.recognizer ?? { model: defaultRecognizerModel },
      inpainter: defaultPipeline?.inpainter ?? {
        model: defaultInpainterModel,
        prompt: defaults?.inpaint ?? undefined,
      },
      translator: {
        ...translator,
        model: defaultPipeline?.translator?.model ?? undefined,
      },
    })

  return (
    <PreferencePage
      title={t('settings.pipeline.title')}
      description={t('settings.pipeline.description')}
      onReset={resetPipeline}
      resetDisabled={!pipelineModified}
    >
      <Stage
        stage='detect'
        onResetModel={
          (detector.model ?? defaultDetectorModel) !== defaultDetectorModel
            ? () => onChange({ ...value, detector: { ...detector, model: defaultDetectorModel } })
            : undefined
        }
        model={
          <ModelSelect
            stage='detect'
            value={detector.model ?? defaultDetectorModel}
            names={detectors}
            onChange={(model) => onChange({ ...value, detector: { ...detector, model } })}
          />
        }
      >
        <PreferenceRow
          title={t('settings.pipeline.options.onomatopoeia')}
          description={t('settings.pipeline.options.onomatopoeiaDescription')}
          onReset={
            (detector.onomatopoeia ?? false) !== defaultOnomatopoeia
              ? () =>
                  onChange({
                    ...value,
                    detector: { ...detector, onomatopoeia: defaultOnomatopoeia },
                  })
              : undefined
          }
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
          onReset={
            (detector.style ?? false) !== defaultStyle
              ? () => onChange({ ...value, detector: { ...detector, style: defaultStyle } })
              : undefined
          }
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
              onReset={
                (detector.dilation ?? null) !== defaultDilation
                  ? () =>
                      onChange({ ...value, detector: { ...detector, dilation: defaultDilation } })
                  : undefined
              }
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
            <PreferenceRow
              title={t('settings.pipeline.thresholds')}
              align='start'
              onReset={
                thresholdsModified
                  ? () =>
                      onChange({
                        ...value,
                        detector: {
                          ...detector,
                          thresholds: {
                            text: defaultTextThreshold,
                            onomatopoeia: defaultOnoThreshold,
                          },
                        },
                      })
                  : undefined
              }
            >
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
        onResetModel={
          (value.recognizer?.model ?? defaultRecognizerModel) !== defaultRecognizerModel
            ? () => onChange({ ...value, recognizer: { model: defaultRecognizerModel } })
            : undefined
        }
        model={
          <ModelSelect
            stage='recognize'
            value={value.recognizer?.model ?? defaultRecognizerModel}
            names={recognizers}
            onChange={(model: Recognizer) => onChange({ ...value, recognizer: { model } })}
          />
        }
      />
      <Stage
        stage='inpaint'
        onResetModel={
          (inpainter.model ?? defaultInpainterModel) !== defaultInpainterModel
            ? () =>
                onChange({ ...value, inpainter: { ...inpainter, model: defaultInpainterModel } })
            : undefined
        }
        model={
          <ModelSelect
            stage='inpaint'
            value={inpainter.model ?? defaultInpainterModel}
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
          onReset={
            inpaintPromptCustomized
              ? () => onChange({ ...value, inpainter: { ...inpainter, prompt: defaults?.inpaint } })
              : undefined
          }
        >
          <div className='space-y-1.5'>
            <TextBox
              label={t('settings.pipeline.options.prompt')}
              value={inpainter.prompt ?? defaults?.inpaint ?? ''}
              onChange={(prompt) => onChange({ ...value, inpainter: { ...inpainter, prompt } })}
            />
            {inpaintPromptCustomized && defaults?.inpaint && (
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
        onResetModel={
          (translator.model ?? '') !== defaultTranslatorModel
            ? () =>
                onChange({
                  ...value,
                  translator: {
                    ...translator,
                    model: defaultPipeline?.translator?.model ?? undefined,
                  },
                })
            : undefined
        }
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
        <PreferenceRow
          title={t('settings.pipeline.translator.moreSettingsTitle')}
          description={t('settings.pipeline.translator.moreSettingsDescription')}
        >
          <Button
            type='button'
            variant='outline'
            size='sm'
            className='gap-1.5 text-[11px]'
            onClick={() => setSettingsTab('translation')}
          >
            {t('settings.pipeline.translator.moreSettings')}
            <ArrowRight className='size-3.5' />
          </Button>
        </PreferenceRow>
      </Stage>
    </PreferencePage>
  )
}

/** A stage's section: what it does, its model, then its options. */
function Stage({
  stage,
  model,
  onResetModel,
  children,
}: {
  stage: StageName
  model: ReactNode
  onResetModel?: () => void
  children?: ReactNode
}) {
  const { t } = useTranslation()
  return (
    <PreferenceSection
      title={t(`settings.pipeline.stages.${stage}.title`)}
      description={t(`settings.pipeline.stages.${stage}.description`)}
    >
      <PreferenceRow title={t('settings.pipeline.model')} onReset={onResetModel}>
        {model}
      </PreferenceRow>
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
