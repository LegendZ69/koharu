'use client'

import { ArrowRight, ChevronRight } from 'lucide-react'
import { type ReactNode, useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
} from '@/components/preferences/PreferenceFields'
import { detectors, inpainters, recognizers } from '@/lib/models'
import { useDefaultPrompts } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import type { Detector, Inpainter, PipelineConfig, Recognizer } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@koharu/ui/components/collapsible'
import { Switch } from '@koharu/ui/components/switch'
import { Textarea } from '@koharu/ui/components/textarea'

type StageName = 'detect' | 'recognize' | 'inpaint' | 'translate'

/** The `[pipeline]` stages in the order they run: the detector with whether it keeps onomatopoeia,
 * style detection, and its mask dilation and lettering thresholds under Advanced, the recognizer,
 * the inpainter with its prompt, and a link to the Translation tab where the translator model and
 * all translation options live without duplication. */
export function PipelinePreferences({
  value,
  defaults: defaultPipeline,
  onChange,
}: {
  value: PipelineConfig
  defaults?: PipelineConfig
  onChange: (value: PipelineConfig) => void
}) {
  const { t } = useTranslation()
  const defaults = useDefaultPrompts().data
  const setSettingsTab = useKoharuStore((state) => state.setSettingsTab)
  const detector = value.detector ?? {}
  const inpainter = value.inpainter ?? {}

  const defaultDetectorModel = defaultPipeline?.detector?.model ?? 'koharu-layout-highres'
  const defaultOnomatopoeia = defaultPipeline?.detector?.onomatopoeia ?? false
  const defaultStyle = defaultPipeline?.detector?.style ?? false
  const defaultDilation = defaultPipeline?.detector?.dilation ?? null
  const defaultTextThreshold = defaultPipeline?.detector?.thresholds?.text ?? null
  const defaultOnoThreshold = defaultPipeline?.detector?.thresholds?.onomatopoeia ?? null
  const defaultRecognizerModel = defaultPipeline?.recognizer?.model ?? 'hayai-ocr'
  const defaultInpainterModel = defaultPipeline?.inpainter?.model ?? 'lama'
  const defaultInpaintPrompt = defaults?.inpaint ?? defaultPipeline?.inpainter?.prompt ?? null

  const inpaintPromptCustomized = Boolean(
    defaultInpaintPrompt != null &&
    inpainter.prompt != null &&
    inpainter.prompt.trim() !== defaultInpaintPrompt.trim(),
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
    inpaintPromptCustomized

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
        prompt: defaultInpaintPrompt ?? undefined,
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
            inpaintPromptCustomized && defaultInpaintPrompt != null
              ? () =>
                  onChange({
                    ...value,
                    inpainter: { ...inpainter, prompt: defaultInpaintPrompt },
                  })
              : undefined
          }
        >
          <TextBox
            label={t('settings.pipeline.options.prompt')}
            value={inpainter.prompt ?? defaultInpaintPrompt ?? ''}
            onChange={(prompt) => onChange({ ...value, inpainter: { ...inpainter, prompt } })}
          />
        </PreferenceRow>
      </Stage>
      <PreferenceSection
        title={t('settings.pipeline.stages.translate.title')}
        description={t('settings.pipeline.stages.translate.description')}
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
      </PreferenceSection>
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
  stage: Exclude<StageName, 'translate'>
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
