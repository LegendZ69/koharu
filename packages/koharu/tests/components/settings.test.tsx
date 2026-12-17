import { QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { ThemeProvider } from 'next-themes'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { LiquidGlassBridge } from '@/components/app/LiquidGlassBridge'
import { ResourceMonitor } from '@/components/editor/ResourceMonitor'
import { SettingsPage } from '@/components/preferences/SettingsPage'
import {
  defaultPreferencesKey,
  modelsKey,
  preferencesKey,
  queryClient,
  vendorsKey,
} from '@/lib/queries'
import { DEFAULT_CANVAS_SETTINGS, DEFAULT_LIQUID_GLASS, useKoharuStore } from '@/lib/store'
import { commands, type Preferences } from '@koharu/ipc/protocol'
import { TooltipProvider } from '@koharu/ui/components/tooltip'

function makeDefaults(): Preferences {
  return {
    pipeline: {
      detector: { model: 'koharu-layout-highres', onomatopoeia: false, style: false },
      recognizer: { model: 'hayai-ocr' },
      inpainter: { model: 'lama' },
      translator: {
        model: undefined,
        vision: true,
        reasoning: null,
        batching: { mode: 'auto' },
        target: 'en-US',
      },
    },
    renderer: {},
    agent: { model: null, reasoning: null },
    providers: {},
  }
}

function renderSettings(
  prefs: Preferences = makeDefaults(),
  defaults: Preferences = makeDefaults(),
  vendors: Array<{ name: string; connected: boolean }> = [],
) {
  vi.spyOn(commands, 'getPreferences').mockResolvedValue(prefs)
  vi.spyOn(commands, 'getDefaultPreferences').mockResolvedValue(defaults)
  vi.spyOn(commands, 'getDefaultPrompts').mockResolvedValue({
    translate_system: 'Translate manga.',
    translate_batch_system: 'Translate manga batch.',
    inpaint: 'Remove text.',
    agent_system: 'Assist with manga translation.',
  })
  vi.spyOn(commands, 'listModels').mockResolvedValue([])
  vi.spyOn(commands, 'listVendors').mockResolvedValue(vendors)
  vi.spyOn(commands, 'setWindowGlass').mockResolvedValue(null)
  vi.spyOn(commands, 'setGlassRegions').mockResolvedValue(null)
  queryClient.setQueryData(preferencesKey, prefs)
  queryClient.setQueryData(defaultPreferencesKey, defaults)
  queryClient.setQueryData(modelsKey, [])
  queryClient.setQueryData(vendorsKey, vendors)

  return render(
    <ThemeProvider
      attribute='class'
      defaultTheme='system'
      enableSystem
      themes={['light', 'dark', 'oled', 'system']}
      disableTransitionOnChange
    >
      <QueryClientProvider client={queryClient}>
        <TooltipProvider>
          <LiquidGlassBridge />
          <SettingsPage />
        </TooltipProvider>
      </QueryClientProvider>
    </ThemeProvider>,
  )
}

describe('SettingsPage themes, deduplication, and resets', () => {
  beforeEach(() => {
    document.documentElement.className = ''
    localStorage.clear()
    useKoharuStore.setState({ settingsOpen: true, settingsTab: 'appearance' })
  })

  it('supports pure OLED Black theme and per-setting reset back to System', async () => {
    const user = userEvent.setup()
    renderSettings()

    const oledButton = await screen.findByRole('button', { name: 'OLED Black' })
    await user.click(oledButton)

    await waitFor(() => expect(document.documentElement.classList.contains('oled')).toBe(true))

    const resetTheme = await screen.findByRole('button', { name: 'Reset Theme to default' })
    await user.click(resetTheme)

    await waitFor(() => expect(document.documentElement.classList.contains('oled')).toBe(false))
  })

  it('defaults Liquid Glass to Regular, switches to Clear/Off, syncs native window glass, and resets', async () => {
    const user = userEvent.setup()
    renderSettings()

    expect(useKoharuStore.getState().liquidGlass).toBe(DEFAULT_LIQUID_GLASS)
    await waitFor(() => expect(document.documentElement.dataset.glass).toBe('regular'))
    await waitFor(() =>
      expect(commands.setWindowGlass).toHaveBeenCalledWith('regular', 'system', false),
    )

    await user.click(await screen.findByRole('button', { name: 'Clear' }))
    await waitFor(() => expect(document.documentElement.dataset.glass).toBe('clear'))
    await waitFor(() =>
      expect(commands.setWindowGlass).toHaveBeenCalledWith('clear', 'system', false),
    )

    await user.click(await screen.findByRole('button', { name: 'Off' }))
    await waitFor(() => expect(document.documentElement.dataset.glass).toBe('off'))
    await waitFor(() =>
      expect(commands.setWindowGlass).toHaveBeenCalledWith('off', 'system', false),
    )

    const resetGlass = await screen.findByRole('button', { name: 'Reset Liquid Glass to default' })
    await user.click(resetGlass)
    await waitFor(() => expect(useKoharuStore.getState().liquidGlass).toBe('regular'))
    await waitFor(() => expect(document.documentElement.dataset.glass).toBe('regular'))
  })

  it('keeps translator model, batching, and reasoning only under Translation and links from Pipeline', async () => {
    const user = userEvent.setup()
    useKoharuStore.setState({ settingsOpen: true, settingsTab: 'pipeline' })
    renderSettings()

    expect(await screen.findByRole('heading', { name: 'Pipeline' })).toBeInTheDocument()
    // Pipeline should not duplicate translator Model, Batching, or Reasoning controls
    expect(screen.queryByRole('button', { name: 'Translator model' })).not.toBeInTheDocument()
    expect(screen.queryByText('Batching')).not.toBeInTheDocument()
    expect(screen.queryByText('Reasoning')).not.toBeInTheDocument()

    // Link button navigates straight to the Translation tab
    await user.click(screen.getByRole('button', { name: 'More translation settings…' }))
    await waitFor(() => expect(useKoharuStore.getState().settingsTab).toBe('translation'))
    expect(await screen.findByRole('button', { name: 'Translation model' })).toBeInTheDocument()
    expect(screen.getByText('Batching mode')).toBeInTheDocument()
    expect(screen.getByText('Reasoning')).toBeInTheDocument()
  })

  it('does not show per-provider reset for unconfigured providers with empty endpoint objects', async () => {
    const defaults = makeDefaults()
    const withEmptyTables: Preferences = {
      ...defaults,
      providers: {
        minimax: {},
        lmstudio: { base_url: 'http://localhost:1234/' },
      },
    }
    useKoharuStore.setState({ settingsOpen: true, settingsTab: 'providers' })
    renderSettings(withEmptyTables, defaults, [
      { name: 'minimax', connected: false },
      { name: 'lmstudio', connected: false },
    ])

    expect(await screen.findByText('MiniMax')).toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: 'Reset MiniMax to default' }),
    ).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Reset LM Studio to default' })).toBeInTheDocument()
  })

  it('disables Typesetting restore button when styles match defaults', async () => {
    const defaults = makeDefaults()
    defaults.renderer = {
      styles: { antique: { Latn: { family: 'CCWildWords', weight: null, italic: null } } },
    }
    const current = structuredClone(defaults)
    useKoharuStore.setState({ settingsOpen: true, settingsTab: 'typesetting' })
    renderSettings(current, defaults)

    const restoreButton = await screen.findByRole('button', { name: 'Restore defaults' })
    expect(restoreButton).toBeDisabled()
  })

  it('resets a modified canvas setting individually and resets all settings without confirmation', async () => {
    const user = userEvent.setup()
    const defaults = makeDefaults()
    const customized: Preferences = {
      ...defaults,
      pipeline: {
        ...defaults.pipeline,
        detector: { ...defaults.pipeline.detector, onomatopoeia: true },
      },
    }
    const savePreferences = vi
      .spyOn(commands, 'savePreferences')
      .mockImplementation(async (next) => next)

    useKoharuStore.setState({
      settingsOpen: true,
      settingsTab: 'canvas',
      canvasColor: 'black',
      editFitWidth: true,
    })
    renderSettings(customized, defaults)

    // Inline reset for Canvas color restores only canvasColor
    const resetColor = await screen.findByRole('button', { name: 'Reset Color to default' })
    await user.click(resetColor)
    expect(useKoharuStore.getState().canvasColor).toBe(DEFAULT_CANVAS_SETTINGS.canvasColor)
    expect(useKoharuStore.getState().editFitWidth).toBe(true)

    // Sidebar Reset all settings resets both store & backend preferences immediately
    await user.click(screen.getByRole('button', { name: 'Reset all settings' }))
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()

    await waitFor(() => expect(savePreferences).toHaveBeenCalledWith(defaults))
    expect(useKoharuStore.getState().editFitWidth).toBe(DEFAULT_CANVAS_SETTINGS.editFitWidth)
  })

  it('removes custom prompt/instruction editors and exposes all built-in prompts read-only', async () => {
    useKoharuStore.setState({ settingsOpen: true, settingsTab: 'translation' })
    renderSettings()

    const singlePrompt = await screen.findByRole('textbox', { name: 'Single-page system prompt' })
    const batchPrompt = screen.getByRole('textbox', { name: 'Batch system prompt' })
    const agentPrompt = screen.getByRole('textbox', { name: 'Agent system prompt' })

    expect(singlePrompt).toHaveAttribute('readonly')
    expect(batchPrompt).toHaveAttribute('readonly')
    expect(agentPrompt).toHaveAttribute('readonly')
    await waitFor(() => expect(singlePrompt).toHaveValue('Translate manga.'))
    expect(batchPrompt).toHaveValue('Translate manga batch.')
    expect(agentPrompt).toHaveValue('Assist with manga translation.')

    expect(screen.queryByText('Additional instructions')).not.toBeInTheDocument()
    expect(screen.queryByText('Agent instructions')).not.toBeInTheDocument()
    expect(
      screen.queryByRole('textbox', { name: 'Additional instructions' }),
    ).not.toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: 'Agent instructions' })).not.toBeInTheDocument()

    const user = userEvent.setup()
    await user.click(screen.getByRole('tab', { name: 'Pipeline' }))
    const inpaintPrompt = await screen.findByRole('textbox', { name: 'Prompt' })
    expect(inpaintPrompt).toHaveAttribute('readonly')
    await waitFor(() => expect(inpaintPrompt).toHaveValue('Remove text.'))
  })
})

describe('ResourceMonitor outside click dismissal', () => {
  beforeEach(() => {
    useKoharuStore.setState({
      resources: {
        process_cpu_percent: 12,
        system_cpu_percent: 25,
        cpu_cores: 18,
        helper_process_count: 2,
        process_memory_bytes: 800 * 1024 * 1024,
        main_process_memory_bytes: 500 * 1024 * 1024,
        system_memory_used_bytes: 14 * 1024 ** 3,
        system_memory_available_bytes: 10 * 1024 ** 3,
        system_memory_total_bytes: 24 * 1024 ** 3,
        updated_at_ms: Date.now(),
        devices: [
          {
            name: 'Apple M5 Pro',
            backend: 'Metal',
            selected: true,
            unified_memory: true,
            utilization_percent: 5,
            renderer_utilization_percent: 3,
            tiler_utilization_percent: 2,
            memory_used_bytes: 512 * 1024 ** 2,
            memory_budget_bytes: 18 * 1024 ** 3,
            process_memory_used_bytes: 80 * 1024 ** 2,
          },
        ],
        loaded_models: [],
      },
    })
  })

  it('closes when clicking outside, clicking the native canvas, or blurring the window', async () => {
    const user = userEvent.setup()
    render(
      <TooltipProvider>
        <div>
          <button type='button'>Outside control</button>
          <ResourceMonitor />
        </div>
      </TooltipProvider>,
    )

    const trigger = screen.getByRole('button', { name: /Memory/i })
    await user.click(trigger)
    expect(await screen.findByText('System resources')).toBeInTheDocument()
    // Full GPU detail renders without truncation
    expect(screen.getByText(/Renderer 3% · Tiler 2%/)).toBeInTheDocument()

    // Clicking inside keeps it open
    fireEvent.pointerDown(screen.getByText('System resources'))
    expect(screen.getByText('System resources')).toBeInTheDocument()

    // Clicking outside closes it
    fireEvent.pointerDown(screen.getByRole('button', { name: 'Outside control' }))
    await waitFor(() => expect(screen.queryByText('System resources')).not.toBeInTheDocument())

    // Reopen and simulate native canvas click via documentElement events
    await user.click(trigger)
    expect(await screen.findByText('System resources')).toBeInTheDocument()
    fireEvent.pointerDown(document.documentElement)
    await waitFor(() => expect(screen.queryByText('System resources')).not.toBeInTheDocument())

    // Reopen and blur window
    await user.click(trigger)
    expect(await screen.findByText('System resources')).toBeInTheDocument()
    fireEvent(window, new Event('blur'))
    await waitFor(() => expect(screen.queryByText('System resources')).not.toBeInTheDocument())
  })
})
