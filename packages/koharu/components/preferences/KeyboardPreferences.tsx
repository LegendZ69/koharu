'use client'

import type { ParseKeys } from 'i18next'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'

import { ListSearch } from '@/components/controls/PickerSearch'
import {
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
} from '@/components/preferences/PreferenceFields'
import { defaultKeyOf, keyOf, toolKeys, useKeyboard, type Shortcut } from '@/lib/shortcuts'
import { useKoharuStore } from '@/lib/store'
import type { Tool } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import { cn } from '@koharu/ui/lib/utils'

const tools = Object.keys(toolKeys) as Tool[]

/** Each shortcut's name. */
const names: Record<Shortcut, ParseKeys> = {
  newWindow: 'menu.newWindow',
  undo: 'menu.undo',
  redo: 'menu.redo',
  paste: 'menu.paste',
  selectAll: 'menu.selectAllLayers',
  deselect: 'fill.deselect',
  delete: 'menu.delete',
  previousPage: 'reader.previous',
  nextPage: 'reader.next',
  zoomIn: 'menu.zoomIn',
  zoomOut: 'menu.zoomOut',
  fit: 'menu.fit',
  fitWidth: 'menu.fitWidth',
  actualSize: 'menu.actualSize',
  original: 'menu.original',
  rulers: 'menu.rulers',
  grid: 'menu.grid',
  snap: 'menu.snapToGrid',
  layers: 'settings.keyboard.layers',
  bold: 'inspector.fontStyles.bold',
  italic: 'inspector.fontStyles.italic',
  biggerType: 'settings.keyboard.biggerType',
  smallerType: 'settings.keyboard.smallerType',
  alignStart: 'inspector.alignLeft',
  alignCenter: 'inspector.alignCenter',
  alignEnd: 'inspector.alignRight',
  tighterLeading: 'settings.keyboard.tighterLeading',
  looserLeading: 'settings.keyboard.looserLeading',
  tighterTracking: 'settings.keyboard.tighterTracking',
  looserTracking: 'settings.keyboard.looserTracking',
  smallerBrush: 'tools.decreaseBrushSize',
  biggerBrush: 'tools.increaseBrushSize',
  ...(Object.fromEntries(tools.map((tool) => [tool, `tools.${tool}`])) as Record<Tool, ParseKeys>),
}

/** The shortcuts as the menus and the bars group them. */
const groups: [ParseKeys, Shortcut[]][] = [
  ['menu.file', ['newWindow']],
  ['menu.edit', ['undo', 'redo', 'paste', 'selectAll', 'deselect', 'delete']],
  [
    'menu.view',
    [
      'previousPage',
      'nextPage',
      'zoomIn',
      'zoomOut',
      'fit',
      'fitWidth',
      'actualSize',
      'original',
      'rulers',
      'grid',
      'snap',
      'layers',
    ],
  ],
  [
    'settings.keyboard.text',
    [
      'bold',
      'italic',
      'biggerType',
      'smallerType',
      'tighterLeading',
      'looserLeading',
      'tighterTracking',
      'looserTracking',
      'alignStart',
      'alignCenter',
      'alignEnd',
    ],
  ],
  ['settings.keyboard.tools', [...tools, 'smallerBrush', 'biggerBrush']],
]

/** Settings → Keyboard, Photoshop's Keyboard Shortcuts and Clip Studio Paint's Shortcut Settings:
 * each command's and tool's key. A click on a key records the next one pressed, reassigning it
 * immediately if another shortcut held it. */
export function KeyboardPreferences() {
  const { t } = useTranslation()
  const keyboard = useKeyboard()
  const keys = useKoharuStore((state) => state.shortcuts)
  const setShortcuts = useKoharuStore((state) => state.setShortcuts)
  const [query, setQuery] = useState('')
  const [recording, setRecording] = useState<Shortcut | null>(null)

  const assign = (shortcut: Shortcut, hotkey: string) => {
    const holder = (Object.keys(names) as Shortcut[]).find(
      (other) => other !== shortcut && keyOf(keys, other) === hotkey,
    )
    const next = { ...keys }
    if (hotkey === defaultKeyOf(shortcut)) delete next[shortcut]
    else next[shortcut] = hotkey
    if (holder !== undefined) next[holder] = null
    setShortcuts(next)
  }
  const anyCustomized = (Object.keys(names) as Shortcut[]).some(
    (shortcut) => keyOf(keys, shortcut) !== defaultKeyOf(shortcut),
  )
  const search = query.trim().toLocaleLowerCase()
  const shown = groups
    .map(
      ([title, shortcuts]) =>
        [
          title,
          shortcuts.filter((shortcut) =>
            [t(names[shortcut]), keyboard.label(shortcut) ?? ''].some((text) =>
              text.toLocaleLowerCase().includes(search),
            ),
          ),
        ] as const,
    )
    .filter(([, shortcuts]) => shortcuts.length > 0)

  return (
    <PreferencePage
      title={t('settings.keyboard.title')}
      description={t('settings.keyboard.description')}
      onReset={() => setShortcuts({})}
      resetDisabled={!anyCustomized}
      resetLabel={t('settings.keyboard.resetAll')}
    >
      <div className='flex items-center gap-2'>
        <ListSearch
          query={query}
          label={t('settings.keyboard.search')}
          className='w-64'
          onChange={setQuery}
        />
      </div>
      {shown.map(([title, shortcuts]) => (
        <PreferenceSection key={title} title={t(title)}>
          {shortcuts.map((shortcut) => {
            const label = keyboard.label(shortcut)
            const listening = recording === shortcut
            const customized = keyOf(keys, shortcut) !== defaultKeyOf(shortcut)
            return (
              <PreferenceRow
                key={shortcut}
                title={t(names[shortcut])}
                onReset={
                  customized
                    ? () => {
                        const next = { ...keys }
                        delete next[shortcut]
                        setShortcuts(next)
                      }
                    : undefined
                }
              >
                <Button
                  type='button'
                  variant='outline'
                  aria-pressed={listening}
                  className={cn(
                    'h-8 min-w-32 justify-start px-3 text-[12px] font-normal',
                    (listening || label === undefined) && 'text-muted-foreground',
                    listening && 'border-ring ring-3 ring-ring/50',
                  )}
                  onClick={() => setRecording(listening ? null : shortcut)}
                  onBlur={() => listening && setRecording(null)}
                  onKeyDown={(event) => {
                    // Tab moves on, which ends the recording.
                    if (!listening || event.key === 'Tab') return
                    event.preventDefault()
                    event.stopPropagation()
                    if (event.key === 'Escape') return setRecording(null)
                    const hotkey = keyboard.read(event.nativeEvent)
                    if (hotkey === null) return
                    setRecording(null)
                    assign(shortcut, hotkey)
                  }}
                >
                  {listening
                    ? t('settings.keyboard.press')
                    : (label ?? t('settings.keyboard.none'))}
                </Button>
              </PreferenceRow>
            )
          })}
        </PreferenceSection>
      ))}
      {shown.length === 0 && (
        <p className='text-[12px] text-muted-foreground'>{t('settings.keyboard.noMatch')}</p>
      )}
    </PreferencePage>
  )
}
