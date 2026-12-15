'use client'

import { useState } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import { KernelFaces } from '@/components/controls/KernelFaces'
import { PreferencePage, PreferenceSection } from '@/components/preferences/PreferenceFields'
import { scriptNames } from '@/lib/i18n'
import { useFonts } from '@/lib/queries'
import { SCRIPTS, type Faces } from '@/lib/styles'
import type { RendererConfig } from '@koharu/ipc/protocol'

/** A letter or two of each script, which its menu shows before its name, as Font Book's languages. */
const SAMPLES: Partial<Record<string, string>> = {
  Latn: 'Aa',
  Arab: 'ع',
  Cyrl: 'Бб',
  Beng: 'অ',
  Tibt: 'ཀ',
  Gujr: 'અ',
  Hebr: 'א',
  Deva: 'अ',
  Jpan: 'あ',
  Khmr: 'ក',
  Kore: '가',
  Mymr: 'က',
  Taml: 'அ',
  Telu: 'అ',
  Thai: 'ก',
  Hant: '漢',
  Hans: '汉',
}

/** Normalizes a styles map by stripping empty face/script/kernel records so equality checks
 * don't misfire on `{}` vs `undefined`. */
function normalizeFaces(faces: Faces | undefined): Record<string, Record<string, string>> {
  const out: Record<string, Record<string, string>> = {}
  if (!faces) return out
  for (const [kernel, byScript] of Object.entries(faces)) {
    if (!byScript) continue
    const scripts: Record<string, string> = {}
    for (const [script, face] of Object.entries(byScript)) {
      if (!face) continue
      const family = face.family ?? null
      const weight = face.weight ?? null
      const italic = face.italic ?? null
      if (family == null && weight == null && italic == null) continue
      scripts[script] = JSON.stringify([family, weight, italic])
    }
    if (Object.keys(scripts).length > 0) out[kernel] = scripts
  }
  return out
}

function facesEqual(a: Faces | undefined, b: Faces | undefined): boolean {
  const left = normalizeFaces(a)
  const right = normalizeFaces(b)
  const leftKeys = Object.keys(left)
  const rightKeys = Object.keys(right)
  if (leftKeys.length !== rightKeys.length) return false
  for (const kernel of leftKeys) {
    const lScripts = left[kernel]
    const rScripts = right[kernel]
    if (!rScripts) return false
    const lScriptKeys = Object.keys(lScripts)
    const rScriptKeys = Object.keys(rScripts)
    if (lScriptKeys.length !== rScriptKeys.length) return false
    for (const script of lScriptKeys) {
      if (lScripts[script] !== rScripts[script]) return false
    }
  }
  return true
}

/** The styles each new project starts with, a script at a time, which a project keeps as its own
 * from then on. */
export function TypesettingPreferences({
  value,
  defaults,
  onChange,
}: {
  value: RendererConfig
  defaults?: RendererConfig
  onChange: (value: RendererConfig) => void
}) {
  const { t, i18n } = useTranslation()
  const fonts = useFonts()
  const [script, setScript] = useState(SCRIPTS[0])
  const names = scriptNames(i18n.language)
  const faces: Faces = value.styles ?? {}
  const stylesModified = defaults !== undefined && !facesEqual(value.styles, defaults.styles)
  return (
    <PreferencePage
      title={t('settings.typesetting.title')}
      description={t('settings.typesetting.description')}
      onReset={() => onChange({ ...value, styles: undefined })}
      resetDisabled={!stylesModified}
      resetLabel={t('settings.typesetting.restore')}
    >
      <PreferenceSection
        title={t('settings.typesetting.styles')}
        description={t('settings.typesetting.stylesDescription')}
      >
        {/* The script, as Firefox's Fonts for, and a way back to Koharu's own styles, as a
          browser's Reset settings. */}
        <div className='flex items-center gap-3 py-3.5'>
          <span className='text-[12px] font-medium'>{t('settings.typesetting.script')}</span>
          <Choice
            className='w-48'
            value={script}
            choices={Object.fromEntries(
              SCRIPTS.map((code) => [
                code,
                <span key={code} className='flex min-w-0 items-center gap-2'>
                  {/* In the script's own lang, so a Han sample takes its own region's face. */}
                  <span
                    aria-hidden
                    lang={`und-${code}`}
                    className='grid size-5 shrink-0 place-items-center rounded-xs bg-primary/10 text-[11px] font-medium text-primary'
                  >
                    {SAMPLES[code]}
                  </span>
                  <span className='truncate'>{names.of(code) ?? code}</span>
                </span>,
              ]),
            )}
            label={t('settings.typesetting.script')}
            onChange={setScript}
          />
        </div>
        <KernelFaces
          script={script}
          faces={faces}
          families={fonts.data ?? []}
          disabled={fonts.isPending}
          onChange={(kernel, face) => {
            const { [script]: _, ...others } = faces[kernel] ?? {}
            const cells = face ? { ...others, [script]: face } : others
            onChange({ ...value, styles: { ...faces, [kernel]: cells } })
          }}
        />
      </PreferenceSection>
      {fonts.isError && (
        <p role='status' className='-mt-6 text-[10px] leading-4 text-destructive'>
          {t('settings.typesetting.loadError')}
        </p>
      )}
    </PreferencePage>
  )
}
