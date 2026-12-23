'use client'

import { useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'

import { TitleBar } from '@/components/app/TitleBar'
import { Editor } from '@/components/editor/Editor'
import { SettingsPage } from '@/components/preferences/SettingsPage'
import { StartView } from '@/components/start/StartView'
import { useProject, useSystemGlass } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { cn } from '@koharu/ui/lib/utils'

export function KoharuApp() {
  const { t } = useTranslation()
  const project = useProject().data
  const selectedPages = useKoharuStore((state) => state.selectedPages)
  const selectPages = useKoharuStore((state) => state.selectPages)
  const selectLayers = useKoharuStore((state) => state.selectLayers)
  const setReading = useKoharuStore((state) => state.setReading)
  const projectLoaded = project !== undefined
  const settingsOpen = useKoharuStore((state) => state.settingsOpen)
  const liquidGlass = useKoharuStore((state) => state.liquidGlass)
  const systemGlass = useSystemGlass().data
  const glassActive =
    liquidGlass !== 'off' &&
    !(liquidGlass === 'system' && Boolean(systemGlass?.reduce_transparency))
  const activePage = project?.page
  const activeProjectName = project?.name ?? null
  const lastProjectRef = useRef<string | null>(null)
  const editorOpen = project !== undefined && project !== null && !settingsOpen

  useEffect(() => {
    if (activeProjectName === lastProjectRef.current) return
    lastProjectRef.current = activeProjectName
    if (activeProjectName) {
      const savedReading = Boolean(useKoharuStore.getState().projectReadingModes[activeProjectName])
      setReading(savedReading)
    } else {
      setReading(false)
    }
  }, [activeProjectName, setReading])

  useEffect(() => {
    if (!projectLoaded || selectedPages.length > 0) return
    selectPages(activePage ? [activePage] : [])
    selectLayers([])
  }, [activePage, projectLoaded, selectLayers, selectPages, selectedPages.length])

  return (
    <div
      className={cn(
        'relative flex h-screen w-screen flex-col overflow-hidden text-foreground',
        editorOpen || glassActive ? 'bg-transparent' : 'bg-[var(--surface-titlebar)]',
      )}
    >
      <TitleBar />
      {settingsOpen ? (
        <SettingsPage />
      ) : project === undefined ? (
        <main className='grid min-h-0 flex-1 place-items-center bg-[var(--surface-sheet)]'>
          <div className='flex items-center gap-3 text-[12px] text-muted-foreground'>
            <span className='size-2 rounded-full bg-primary' />
            {t('startup.opening')}
          </div>
        </main>
      ) : project === null ? (
        <StartView />
      ) : (
        <Editor />
      )}
    </div>
  )
}
