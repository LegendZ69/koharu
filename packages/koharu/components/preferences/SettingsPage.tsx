'use client'

import {
  ArrowLeft,
  Contrast,
  Cpu,
  Gpu,
  Keyboard,
  KeyRound,
  Languages,
  Library,
  Monitor,
  Moon,
  Palette,
  Pencil,
  RotateCcw,
  Sun,
  Type,
} from 'lucide-react'
import { useTheme } from 'next-themes'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import { ColorWell } from '@/components/controls/ColorWell'
import { GalleryPreferences } from '@/components/preferences/GalleryPreferences'
import { HardwarePreferences } from '@/components/preferences/HardwarePreferences'
import { KeyboardPreferences } from '@/components/preferences/KeyboardPreferences'
import { PipelinePreferences } from '@/components/preferences/PipelinePreferences'
import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
} from '@/components/preferences/PreferenceFields'
import { ProviderPreferences } from '@/components/preferences/ProviderPreferences'
import { TranslationPreferences } from '@/components/preferences/TranslationPreferences'
import { TypesettingPreferences } from '@/components/preferences/TypesettingPreferences'
import { nativeNames } from '@/lib/i18n'
import {
  modelsKey,
  preferencesKey,
  queryClient,
  refresh,
  useDefaultPreferences,
  useEditPreferences,
  useModels,
  usePreferences,
  useSavePreferences,
  vendorsKey,
} from '@/lib/queries'
import {
  DEFAULT_CANVAS_SETTINGS,
  useKoharuStore,
  type CanvasColor,
  type ReaderFit,
  type ReaderLayout,
  type SettingsTab,
} from '@/lib/store'
import { commands } from '@koharu/ipc/protocol'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@koharu/ui/components/alert-dialog'
import { Button } from '@koharu/ui/components/button'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { Switch } from '@koharu/ui/components/switch'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@koharu/ui/components/tabs'
import { ToggleGroup, ToggleGroupItem } from '@koharu/ui/components/toggle-group'

const tabs = [
  ['appearance', Palette],
  ['canvas', Pencil],
  ['keyboard', Keyboard],
  ['hardware', Gpu],
  ['pipeline', Cpu],
  ['providers', KeyRound],
  ['translation', Languages],
  ['typesetting', Type],
  ['gallery', Library],
] as const

export function SettingsPage() {
  const { t, i18n } = useTranslation()
  const { setTheme } = useTheme()
  const setOpen = useKoharuStore((state) => state.setSettingsOpen)
  const settingsTab = useKoharuStore((state) => state.settingsTab)
  const setSettingsTab = useKoharuStore((state) => state.setSettingsTab)
  const resetAllWorkspaceSettings = useKoharuStore((state) => state.resetAllWorkspaceSettings)
  const preferences = usePreferences().data
  const defaultPreferences = useDefaultPreferences().data
  const modelsQuery = useModels()
  const models = modelsQuery.data ?? []
  const { edit, flush } = useEditPreferences()
  const savePreferences = useSavePreferences()
  const [confirmResetAll, setConfirmResetAll] = useState(false)

  // What the file holds as the page opens, which a save under way would answer itself.
  useEffect(() => {
    void refresh(vendorsKey, modelsKey)
    if (!queryClient.isMutating({ mutationKey: preferencesKey })) void refresh(preferencesKey)
  }, [])

  const resetAllSettings = async () => {
    setConfirmResetAll(false)
    setTheme('system')
    void i18n.changeLanguage('en-US')
    resetAllWorkspaceSettings()
    flush()
    const defaults = defaultPreferences ?? (await commands.getDefaultPreferences())
    savePreferences.mutate(defaults)
  }

  return (
    <Tabs
      value={settingsTab}
      onValueChange={(next) => setSettingsTab(next as SettingsTab)}
      orientation='vertical'
      className='settings-page min-h-0 flex-1 gap-0 bg-[var(--surface-sidebar)] text-foreground'
    >
      <nav className='flex w-64 shrink-0 flex-col px-3 py-4'>
        <Button
          type='button'
          variant='ghost'
          className='mb-5 h-9 justify-start gap-2 rounded-lg px-2 text-[12px] text-muted-foreground hover:bg-foreground/[0.06] hover:text-foreground'
          onClick={() => {
            flush()
            setOpen(false)
          }}
        >
          <ArrowLeft className='size-4' /> {t('settings.backToEditor')}
        </Button>
        <p className='mb-2 px-2 text-[10px] font-semibold tracking-[0.14em] text-muted-foreground uppercase'>
          {t('settings.title')}
        </p>
        <TabsList className='w-full gap-1 bg-transparent p-0'>
          {tabs.map(([id, Icon]) => (
            <TabsTrigger
              key={id}
              value={id}
              className='h-10 flex-none gap-3 rounded-lg px-3 text-[12px] font-normal text-muted-foreground hover:bg-foreground/[0.06] data-active:bg-accent data-active:text-accent-foreground group-data-[variant=default]/tabs-list:data-active:shadow-none data-active:hover:bg-accent data-active:hover:text-accent-foreground dark:data-active:border-transparent dark:data-active:bg-accent dark:data-active:text-accent-foreground'
            >
              <Icon /> {t(`settings.tabs.${id}`)}
            </TabsTrigger>
          ))}
        </TabsList>
        <div className='mt-auto border-t border-border/60 pt-3'>
          <Button
            type='button'
            variant='ghost'
            size='sm'
            className='h-9 w-full justify-start gap-2 rounded-lg px-3 text-[11px] text-muted-foreground hover:bg-destructive/10 hover:text-destructive'
            onClick={() => setConfirmResetAll(true)}
          >
            <RotateCcw className='size-3.5' />
            {t('settings.resetAll')}
          </Button>
        </div>
      </nav>
      <main className='relative z-10 flex min-w-0 flex-1 flex-col overflow-hidden rounded-tl-2xl bg-[var(--surface-canvas)] shadow-[var(--shadow-content)]'>
        <header className='flex h-14 shrink-0 items-center border-b border-border/80 px-8'>
          <h1 className='text-[13px] font-semibold tracking-[-0.02em]'>{t('settings.title')}</h1>
        </header>
        <ScrollArea className='min-h-0 flex-1'>
          <div className='mx-auto w-full max-w-4xl px-10 py-10'>
            <TabsContent value='appearance'>
              <AppearancePreferences />
            </TabsContent>
            <TabsContent value='canvas'>
              <CanvasPreferences />
            </TabsContent>
            <TabsContent value='keyboard'>
              <KeyboardPreferences />
            </TabsContent>
            <TabsContent value='hardware'>
              <HardwarePreferences />
            </TabsContent>
            <TabsContent value='pipeline'>
              {preferences ? (
                <PipelinePreferences
                  value={preferences.pipeline}
                  defaults={defaultPreferences?.pipeline}
                  models={models}
                  modelsLoading={modelsQuery.isFetching}
                  onRefreshModels={() => void modelsQuery.refetch()}
                  onChange={(pipeline) => edit({ ...preferences, pipeline })}
                />
              ) : (
                <LoadingPreferences />
              )}
            </TabsContent>
            <TabsContent value='providers'>
              {preferences ? (
                <ProviderPreferences
                  value={preferences.providers}
                  onChange={(providers) => edit({ ...preferences, providers })}
                />
              ) : (
                <LoadingPreferences />
              )}
            </TabsContent>
            <TabsContent value='translation'>
              {preferences ? (
                <TranslationPreferences
                  value={preferences.pipeline.translator ?? {}}
                  agent={preferences.agent}
                  defaults={defaultPreferences?.pipeline.translator ?? undefined}
                  agentDefaults={defaultPreferences?.agent}
                  models={models}
                  modelsLoading={modelsQuery.isFetching}
                  onRefreshModels={() => void modelsQuery.refetch()}
                  onChange={(translator) =>
                    edit({
                      ...preferences,
                      pipeline: { ...preferences.pipeline, translator },
                    })
                  }
                  onAgentChange={(agent) => edit({ ...preferences, agent })}
                  onResetAll={() =>
                    edit({
                      ...preferences,
                      pipeline: {
                        ...preferences.pipeline,
                        translator: defaultPreferences?.pipeline.translator ?? {},
                      },
                      agent: defaultPreferences?.agent ?? {},
                    })
                  }
                />
              ) : (
                <LoadingPreferences />
              )}
            </TabsContent>
            <TabsContent value='gallery'>
              <GalleryPreferences />
            </TabsContent>
            <TabsContent value='typesetting'>
              {preferences ? (
                <TypesettingPreferences
                  value={preferences.renderer}
                  onChange={(renderer) => edit({ ...preferences, renderer })}
                />
              ) : (
                <LoadingPreferences />
              )}
            </TabsContent>
          </div>
        </ScrollArea>
      </main>
      <AlertDialog open={confirmResetAll} onOpenChange={setConfirmResetAll}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('settings.resetAllTitle')}</AlertDialogTitle>
            <AlertDialogDescription>{t('settings.resetAllDescription')}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t('common.cancel')}</AlertDialogCancel>
            <AlertDialogAction variant='destructive' onClick={() => void resetAllSettings()}>
              {t('settings.resetAllAction')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </Tabs>
  )
}

function AppearancePreferences() {
  const { theme, setTheme } = useTheme()
  const { t, i18n } = useTranslation()
  const themes = [
    ['light', Sun],
    ['dark', Moon],
    ['oled', Contrast],
    ['system', Monitor],
  ] as const
  const themeModified = (theme ?? 'system') !== 'system'
  const languageModified = i18n.language !== 'en-US'

  return (
    <PreferencePage
      title={t('settings.appearance.title')}
      description={t('settings.appearance.description')}
      onReset={() => {
        setTheme('system')
        void i18n.changeLanguage('en-US')
      }}
      resetDisabled={!themeModified && !languageModified}
    >
      <PreferenceSection title={t('settings.appearance.interface')}>
        <PreferenceRow
          title={t('settings.appearance.theme')}
          description={t('settings.appearance.themeDescription')}
          onReset={themeModified ? () => setTheme('system') : undefined}
        >
          <ToggleGroup
            value={theme ? [theme] : []}
            onValueChange={([next]) => next && setTheme(next)}
            aria-label={t('settings.appearance.theme')}
            className='grid w-full grid-cols-4 gap-0 rounded-xl border border-input bg-background p-0.5'
          >
            {themes.map(([value, Icon]) => (
              <ToggleGroupItem
                key={value}
                value={value}
                className='h-9 gap-1.5 px-2 text-[10px] text-muted-foreground aria-pressed:bg-primary aria-pressed:text-primary-foreground hover:aria-pressed:bg-primary/90'
              >
                <Icon className='size-3.5 shrink-0' />{' '}
                <span className='truncate'>{t(`settings.appearance.themes.${value}`)}</span>
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        </PreferenceRow>
        <PreferenceRow
          title={t('settings.appearance.language')}
          onReset={languageModified ? () => void i18n.changeLanguage('en-US') : undefined}
        >
          <Choice
            value={i18n.language}
            choices={nativeNames}
            label={t('settings.appearance.language')}
            onChange={(language) => void i18n.changeLanguage(language)}
          />
        </PreferenceRow>
      </PreferenceSection>
    </PreferencePage>
  )
}

/** Photoshop's canvas colors, in its menu's order. */
const canvasColors: CanvasColor[] = [
  'default',
  'black',
  'darkGray',
  'mediumGray',
  'lightGray',
  'custom',
]

/** The canvas's settings: the color around the page, and its grid's spacing, Photoshop's Guides,
 * Grid & Slices preferences: a gridline's distance and its subdivisions; the View menu shows and
 * snaps to the grid. */
function CanvasPreferences() {
  const { t } = useTranslation()
  const grid = useKoharuStore((state) => state.grid)
  const setGrid = useKoharuStore((state) => state.setGrid)
  const canvasColor = useKoharuStore((state) => state.canvasColor)
  const setCanvasColor = useKoharuStore((state) => state.setCanvasColor)
  const customCanvasColor = useKoharuStore((state) => state.customCanvasColor)
  const setCustomCanvasColor = useKoharuStore((state) => state.setCustomCanvasColor)
  const editFitWidth = useKoharuStore((state) => state.editFitWidth)
  const setEditFitWidth = useKoharuStore((state) => state.setEditFitWidth)
  const editScrollPages = useKoharuStore((state) => state.editScrollPages)
  const setEditScrollPages = useKoharuStore((state) => state.setEditScrollPages)
  const readerLayout = useKoharuStore((state) => state.readerLayout)
  const setReaderLayout = useKoharuStore((state) => state.setReaderLayout)
  const readerFit = useKoharuStore((state) => state.readerFit)
  const setReaderFit = useKoharuStore((state) => state.setReaderFit)
  const resetCanvasSettings = useKoharuStore((state) => state.resetCanvasSettings)
  const colors = Object.fromEntries(
    canvasColors.map((color) => [color, t(`settings.canvas.colors.${color}`)]),
  ) as Record<CanvasColor, string>
  const readerLayouts: Record<ReaderLayout, string> = {
    continuous: t('reader.continuous'),
    single: t('reader.singlePage'),
    spread: t('reader.spread'),
  }
  const readerFits: Record<ReaderFit, string> = {
    width: t('menu.fitWidth'),
    window: t('menu.fit'),
  }
  const colorModified =
    canvasColor !== DEFAULT_CANVAS_SETTINGS.canvasColor ||
    (canvasColor === 'custom' && customCanvasColor !== DEFAULT_CANVAS_SETTINGS.customCanvasColor)
  const gridModified =
    grid.every !== DEFAULT_CANVAS_SETTINGS.grid.every ||
    grid.subdivisions !== DEFAULT_CANVAS_SETTINGS.grid.subdivisions
  const fitWidthModified = editFitWidth !== DEFAULT_CANVAS_SETTINGS.editFitWidth
  const scrollPagesModified = editScrollPages !== DEFAULT_CANVAS_SETTINGS.editScrollPages
  const layoutModified = readerLayout !== DEFAULT_CANVAS_SETTINGS.readerLayout
  const fitModified = readerFit !== DEFAULT_CANVAS_SETTINGS.readerFit
  const canvasModified =
    colorModified ||
    gridModified ||
    fitWidthModified ||
    scrollPagesModified ||
    layoutModified ||
    fitModified

  return (
    <PreferencePage
      title={t('settings.canvas.title')}
      description={t('settings.canvas.description')}
      onReset={resetCanvasSettings}
      resetDisabled={!canvasModified}
    >
      {/* Photoshop's canvas color, which its menu on the area around the image picks. */}
      <PreferenceSection
        title={t('settings.canvas.background')}
        description={t('settings.canvas.backgroundDescription')}
      >
        <PreferenceRow
          title={t('settings.canvas.color')}
          onReset={
            colorModified
              ? () => {
                  setCanvasColor(DEFAULT_CANVAS_SETTINGS.canvasColor)
                  setCustomCanvasColor(DEFAULT_CANVAS_SETTINGS.customCanvasColor)
                }
              : undefined
          }
        >
          <div className='flex items-center gap-2'>
            <Choice
              value={canvasColor}
              choices={colors}
              label={t('settings.canvas.color')}
              onChange={setCanvasColor}
            />
            {canvasColor === 'custom' && (
              <ColorWell
                label={t('settings.canvas.customColor')}
                value={customCanvasColor}
                onChange={setCustomCanvasColor}
              />
            )}
          </div>
        </PreferenceRow>
      </PreferenceSection>
      <PreferenceSection
        title={t('settings.canvas.grid')}
        description={t('settings.canvas.gridDescription')}
      >
        <PreferenceRow
          title={t('settings.canvas.spacing')}
          description={t('settings.canvas.spacingDescription')}
          align='start'
          onReset={
            gridModified
              ? () =>
                  setGrid({
                    every: DEFAULT_CANVAS_SETTINGS.grid.every,
                    subdivisions: DEFAULT_CANVAS_SETTINGS.grid.subdivisions,
                  })
              : undefined
          }
        >
          <div className='grid grid-cols-2 gap-2'>
            <NumberField
              label={t('settings.canvas.gridlineEvery')}
              value={grid.every}
              min={1}
              max={10000}
              step={1}
              integer
              onChange={(every) => every !== null && setGrid({ every })}
            />
            <NumberField
              label={t('settings.canvas.subdivisions')}
              value={grid.subdivisions}
              min={1}
              max={100}
              step={1}
              integer
              onChange={(subdivisions) => subdivisions !== null && setGrid({ subdivisions })}
            />
          </div>
        </PreferenceRow>
      </PreferenceSection>
      <PreferenceSection
        title={t('settings.canvas.navigation')}
        description={t('settings.canvas.navigationDescription')}
      >
        <PreferenceRow
          title={t('settings.canvas.editFitWidth')}
          description={t('settings.canvas.editFitWidthDescription')}
          onReset={
            fitWidthModified
              ? () => setEditFitWidth(DEFAULT_CANVAS_SETTINGS.editFitWidth)
              : undefined
          }
        >
          <Switch
            aria-label={t('settings.canvas.editFitWidth')}
            checked={editFitWidth}
            onCheckedChange={setEditFitWidth}
          />
        </PreferenceRow>
        <PreferenceRow
          title={t('settings.canvas.editScrollPages')}
          description={t('settings.canvas.editScrollPagesDescription')}
          onReset={
            scrollPagesModified
              ? () => setEditScrollPages(DEFAULT_CANVAS_SETTINGS.editScrollPages)
              : undefined
          }
        >
          <Switch
            aria-label={t('settings.canvas.editScrollPages')}
            checked={editScrollPages}
            onCheckedChange={setEditScrollPages}
          />
        </PreferenceRow>
      </PreferenceSection>
      <PreferenceSection
        title={t('settings.canvas.reader')}
        description={t('settings.canvas.readerDescription')}
      >
        <PreferenceRow
          title={t('settings.canvas.readerLayout')}
          onReset={
            layoutModified ? () => setReaderLayout(DEFAULT_CANVAS_SETTINGS.readerLayout) : undefined
          }
        >
          <Choice
            value={readerLayout}
            choices={readerLayouts}
            label={t('settings.canvas.readerLayout')}
            onChange={setReaderLayout}
          />
        </PreferenceRow>
        <PreferenceRow
          title={t('settings.canvas.readerFit')}
          onReset={fitModified ? () => setReaderFit(DEFAULT_CANVAS_SETTINGS.readerFit) : undefined}
        >
          <Choice
            value={readerFit}
            choices={readerFits}
            label={t('settings.canvas.readerFit')}
            onChange={setReaderFit}
          />
        </PreferenceRow>
      </PreferenceSection>
    </PreferencePage>
  )
}

function LoadingPreferences() {
  const { t } = useTranslation()
  return <p className='py-10 text-[12px] text-muted-foreground'>{t('settings.loading')}</p>
}
