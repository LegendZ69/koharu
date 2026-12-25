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
import {
  DEFAULT_CANVAS_SETTINGS,
  DEFAULT_HDR_ENABLED,
  DEFAULT_LIQUID_GLASS,
  useKoharuStore,
} from '@/lib/store'
import { commands, type Model, type Preferences } from '@koharu/ipc/protocol'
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
        use_batch_api: true,
        batching: { mode: 'auto' },
        target: 'en-US',
      },
    },
    renderer: {},
    agent: { model: null, reasoning: null },
    providers: {},
    hardware: {
      device: null,
      rayon_threads: null,
      tokio_worker_threads: null,
      tokio_max_blocking_threads: null,
      torch_threads: null,
      llm_threads: null,
      max_in_flight_pages: null,
      model_keep_alive_secs: null,
      flush_gpu_cache_after_stage: false,
      cudnn_enabled: null,
      cudnn_benchmark: false,
      parallel_stages: false,
    },
  }
}

function renderSettings(
  prefs: Preferences = makeDefaults(),
  defaults: Preferences = makeDefaults(),
  vendors: Array<{ name: string; connected: boolean }> = [],
  models: Model[] = [],
) {
  vi.spyOn(commands, 'getPreferences').mockResolvedValue(prefs)
  vi.spyOn(commands, 'getDefaultPreferences').mockResolvedValue(defaults)
  vi.spyOn(commands, 'getDefaultPrompts').mockResolvedValue({
    translate_system: 'Translate manga.',
    translate_batch_system: 'Translate manga batch.',
    inpaint: 'Remove text.',
    agent_system: 'Assist with manga translation.',
  })
  vi.spyOn(commands, 'listModels').mockResolvedValue(models)
  vi.spyOn(commands, 'refreshModels').mockResolvedValue(models)
  vi.spyOn(commands, 'checkModelCapabilities').mockResolvedValue(null)
  vi.spyOn(commands, 'listVendors').mockResolvedValue(vendors)
  vi.spyOn(commands, 'getHardware').mockResolvedValue([
    {
      device: {
        name: 'MTL0',
        index: 0,
        description: 'Apple M5 Pro',
        backend: { kind: 'metal' },
        integrated: true,
      },
      status: {
        kind: 'running',
        memory: { free: 16 * 1024 ** 3, total: 18 * 1024 ** 3 },
      },
    },
  ])
  vi.spyOn(commands, 'getHardwareCapabilities').mockResolvedValue({
    logical_cores: 14,
    physical_cores: 14,
    performance_cores: 10,
    default_llm_threads: 8,
    default_max_in_flight_pages: 3,
    default_model_keep_alive_secs: 300,
    active_device: 'MTL0',
    startup_device: null,
    startup_rayon_threads: null,
    startup_tokio_worker_threads: null,
    startup_tokio_max_blocking_threads: null,
  })
  vi.spyOn(commands, 'getSystemGlass').mockResolvedValue({
    native_glass: true,
    interactive_glass: true,
    reduce_transparency: false,
    increase_contrast: false,
    window_corner_radius: 16,
  })
  vi.spyOn(commands, 'setWindowGlass').mockResolvedValue(null)
  vi.spyOn(commands, 'setGlassRegions').mockResolvedValue(null)
  vi.spyOn(commands, 'getDisplayHdr').mockResolvedValue({
    hdr_supported: true,
    dolby_vision_supported: true,
    wide_gamut_supported: true,
    current_edr_headroom: 2.0,
    max_potential_edr_headroom: 8.0,
    enabled: true,
    active: true,
  })
  vi.spyOn(commands, 'setHdrEnabled').mockImplementation(async (enabled) => ({
    hdr_supported: true,
    dolby_vision_supported: true,
    wide_gamut_supported: true,
    current_edr_headroom: 2.0,
    max_potential_edr_headroom: 8.0,
    enabled,
    active: enabled,
  }))
  queryClient.setQueryData(preferencesKey, prefs)
  queryClient.setQueryData(defaultPreferencesKey, defaults)
  queryClient.setQueryData(modelsKey, models)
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
    useKoharuStore.setState({
      settingsOpen: true,
      settingsTab: 'appearance',
      liquidGlass: DEFAULT_LIQUID_GLASS,
    })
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

  it('defaults Liquid Glass to official Regular, switches to Clear/Off, syncs native window glass & concentric corner radius, and resets', async () => {
    const user = userEvent.setup()
    renderSettings()

    expect(useKoharuStore.getState().liquidGlass).toBe('regular')
    await waitFor(() => expect(document.documentElement.dataset.glass).toBe('regular'))
    await waitFor(() => expect(document.documentElement.dataset.nativeGlass).toBe('true'))
    await waitFor(() =>
      expect(document.documentElement.style.getPropertyValue('--window-corner-radius')).toBe(
        '16px',
      ),
    )
    await waitFor(() =>
      expect(commands.setWindowGlass).toHaveBeenCalledWith('regular', 'system', 'light'),
    )
    expect(
      await screen.findByText('Native macOS Liquid Glass active with interactive controls.'),
    ).toBeInTheDocument()

    await user.click(await screen.findByRole('button', { name: 'Clear' }))
    await waitFor(() => expect(document.documentElement.dataset.glass).toBe('clear'))
    await waitFor(() =>
      expect(commands.setWindowGlass).toHaveBeenCalledWith('clear', 'system', 'light'),
    )

    // Switching Dark -> Light must immediately send tone 'light' (never stale DOM .dark class).
    await user.click(await screen.findByRole('button', { name: 'Dark' }))
    await waitFor(() =>
      expect(commands.setWindowGlass).toHaveBeenLastCalledWith('clear', 'dark', 'dark'),
    )
    await user.click(await screen.findByRole('button', { name: 'Light' }))
    await waitFor(() =>
      expect(commands.setWindowGlass).toHaveBeenLastCalledWith('clear', 'light', 'light'),
    )

    await user.click(await screen.findByRole('button', { name: 'Off' }))
    await waitFor(() => expect(document.documentElement.dataset.glass).toBe('off'))
    await waitFor(() => expect(document.documentElement.dataset.nativeGlass).toBe('false'))
    await waitFor(() =>
      expect(commands.setWindowGlass).toHaveBeenCalledWith('off', 'light', 'light'),
    )

    const resetGlass = await screen.findByRole('button', { name: 'Reset Liquid Glass to default' })
    await user.click(resetGlass)
    await waitFor(() => expect(useKoharuStore.getState().liquidGlass).toBe('regular'))
    await waitFor(() => expect(document.documentElement.dataset.glass).toBe('regular'))
  })

  it('classifies chrome, interactive control, and transient overlay glass regions and honors OS accessibility flags', async () => {
    vi.spyOn(commands, 'getSystemGlass').mockResolvedValue({
      native_glass: true,
      interactive_glass: true,
      reduce_transparency: true,
      increase_contrast: true,
      window_corner_radius: 0,
    })
    vi.spyOn(commands, 'setWindowGlass').mockResolvedValue(null)
    const setGlassRegions = vi.spyOn(commands, 'setGlassRegions').mockResolvedValue(null)
    queryClient.clear()

    const { container } = render(
      <ThemeProvider
        attribute='class'
        defaultTheme='dark'
        enableSystem={false}
        themes={['light', 'dark', 'oled', 'system']}
        disableTransitionOnChange
      >
        <QueryClientProvider client={queryClient}>
          <LiquidGlassBridge />
          <aside data-liquid-glass='chrome' style={{ borderRadius: '10px' }} />
          <div data-liquid-glass='control' style={{ borderRadius: '16px' }} />
          <section data-liquid-glass='surface' style={{ borderRadius: '14px' }} />
          <div data-slot='popover-content' style={{ borderRadius: '12px' }} />
        </QueryClientProvider>
      </ThemeProvider>,
    )

    const nodes = container.querySelectorAll('[data-liquid-glass], [data-slot="popover-content"]')
    nodes.forEach((node, index) => {
      vi.spyOn(node, 'getBoundingClientRect').mockReturnValue({
        x: index * 100,
        y: 20,
        left: index * 100,
        top: 20,
        right: index * 100 + 80,
        bottom: 60,
        width: 80,
        height: 40,
        toJSON: () => ({}),
      } as DOMRect)
    })
    fireEvent(window, new Event('resize'))

    await waitFor(() => {
      expect(document.documentElement.dataset.reduceTransparency).toBe('true')
      expect(document.documentElement.dataset.increaseContrast).toBe('true')
      expect(document.documentElement.style.getPropertyValue('--window-corner-radius')).toBe('0px')
      expect(setGlassRegions).toHaveBeenLastCalledWith([
        {
          x: 0,
          y: 20,
          width: 80,
          height: 40,
          radius: 10,
          layer: 'chrome',
          interactive: false,
          force_regular: true,
        },
        {
          x: 100,
          y: 20,
          width: 80,
          height: 40,
          radius: 16,
          layer: 'chrome',
          interactive: true,
          force_regular: false,
        },
        {
          x: 200,
          y: 20,
          width: 80,
          height: 40,
          radius: 14,
          layer: 'overlay',
          interactive: false,
          force_regular: false,
        },
        {
          x: 300,
          y: 20,
          width: 80,
          height: 40,
          radius: 12,
          layer: 'overlay',
          interactive: false,
          force_regular: false,
        },
      ])
    })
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
    expect(screen.getByText('Official Batch API')).toBeInTheDocument()
    expect(screen.getByText('Standard batching mode')).toBeInTheDocument()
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

describe('HardwarePreferences customization and upstream defaults', () => {
  beforeEach(() => {
    localStorage.clear()
    useKoharuStore.setState({ settingsOpen: true, settingsTab: 'hardware' })
  })

  it('defaults to upstream koharu-rs/koharu settings, supports Cool/Balanced/Performance/Max presets, and resets cleanly', async () => {
    const user = userEvent.setup()
    const saveSpy = vi.spyOn(commands, 'savePreferences').mockImplementation(async (prefs) => prefs)
    renderSettings()

    expect(await screen.findByRole('heading', { name: 'Hardware' })).toBeInTheDocument()
    expect(await screen.findByText('Apple M5 Pro')).toBeInTheDocument()
    expect(screen.getByText('Automatic (Best GPU)')).toBeInTheDocument()

    // Apply Cool preset
    await user.click(screen.getByRole('button', { name: /^Cool\b/i }))
    await waitFor(() =>
      expect(saveSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          hardware: expect.objectContaining({
            rayon_threads: 4,
            tokio_worker_threads: 4,
            tokio_max_blocking_threads: 8,
            max_in_flight_pages: 1,
            model_keep_alive_secs: 120,
            flush_gpu_cache_after_stage: true,
          }),
        }),
      ),
    )

    // Apply Balanced preset
    await user.click(screen.getByRole('button', { name: /^Balanced\b/i }))
    await waitFor(() =>
      expect(saveSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          hardware: expect.objectContaining({
            rayon_threads: 8,
            tokio_worker_threads: 6,
            tokio_max_blocking_threads: 16,
            torch_threads: 8,
            llm_threads: 8,
            max_in_flight_pages: 3,
            flush_gpu_cache_after_stage: false,
          }),
        }),
      ),
    )

    // Apply Performance preset
    await user.click(screen.getByRole('button', { name: /^Performance\b/i }))
    await waitFor(() =>
      expect(saveSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          hardware: expect.objectContaining({
            rayon_threads: 11,
            tokio_worker_threads: 10,
            tokio_max_blocking_threads: 64,
            max_in_flight_pages: 6,
            model_keep_alive_secs: 600,
          }),
        }),
      ),
    )

    // Apply Max preset
    await user.click(screen.getByRole('button', { name: /^Max\b/i }))
    await waitFor(() =>
      expect(saveSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          hardware: expect.objectContaining({
            rayon_threads: 14,
            tokio_worker_threads: 14,
            tokio_max_blocking_threads: 512,
            torch_threads: 14,
            llm_threads: 14,
            max_in_flight_pages: 16,
            model_keep_alive_secs: 1800,
          }),
        }),
      ),
    )

    // Restart notice appears because startup-only thread pools changed
    expect(await screen.findByText(/take effect after restarting Koharu/i)).toBeInTheDocument()

    // Reset back to upstream koharu-rs/koharu defaults
    await user.click(screen.getByRole('button', { name: 'Koharu Defaults (upstream)' }))
    await waitFor(() =>
      expect(saveSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          hardware: expect.objectContaining({
            device: null,
            rayon_threads: null,
            tokio_worker_threads: null,
            tokio_max_blocking_threads: null,
            torch_threads: null,
            llm_threads: null,
            max_in_flight_pages: null,
            model_keep_alive_secs: null,
            flush_gpu_cache_after_stage: false,
          }),
        }),
      ),
    )
  })

  it('stacks Parallel processing stages/processes orthogonally with Koharu Defaults and presets', async () => {
    const user = userEvent.setup()
    const saveSpy = vi.spyOn(commands, 'savePreferences').mockImplementation(async (prefs) => prefs)
    renderSettings()

    const parallelToggle = await screen.findByRole('switch', {
      name: 'Parallel processing stages & processes',
    })
    expect(parallelToggle).not.toBeChecked()

    // Turning parallel processing on stacks on top of Koharu Defaults (all preset fields stay null/default)
    await user.click(parallelToggle)
    await waitFor(() =>
      expect(saveSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          hardware: expect.objectContaining({
            rayon_threads: null,
            max_in_flight_pages: null,
            parallel_stages: true,
          }),
        }),
      ),
    )

    // Switching presets preserves parallel_stages = true
    await user.click(screen.getByRole('button', { name: /^Performance\b/i }))
    await waitFor(() =>
      expect(saveSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          hardware: expect.objectContaining({
            max_in_flight_pages: 6,
            parallel_stages: true,
          }),
        }),
      ),
    )

    // Switching back to Koharu Defaults (upstream) keeps parallel_stages = true
    await user.click(screen.getByRole('button', { name: 'Koharu Defaults (upstream)' }))
    await waitFor(() =>
      expect(saveSpy).toHaveBeenLastCalledWith(
        expect.objectContaining({
          hardware: expect.objectContaining({
            rayon_threads: null,
            max_in_flight_pages: null,
            parallel_stages: true,
          }),
        }),
      ),
    )
  })
})

describe('Appearance HDR & Dolby Vision detection and toggle', () => {
  beforeEach(() => {
    localStorage.clear()
    useKoharuStore.setState({ settingsOpen: true, settingsTab: 'appearance', hdrEnabled: true })
  })

  it('defaults HDR / Dolby Vision off to match Koharu sRGB and Apple EDR power docs', () => {
    expect(DEFAULT_HDR_ENABLED).toBe(false)
  })

  it('displays detected HDR / Dolby Vision capabilities and toggles HDR output cleanly', async () => {
    const user = userEvent.setup()
    renderSettings()

    expect(await screen.findByText('HDR / Dolby Vision')).toBeInTheDocument()
    expect(await screen.findByText('Dolby Vision')).toBeInTheDocument()
    expect(screen.getByText('HDR · 8.0× EDR')).toBeInTheDocument()

    const hdrSwitch = screen.getByRole('switch', { name: 'HDR / Dolby Vision' })
    expect(hdrSwitch).toBeChecked()

    await user.click(hdrSwitch)
    await waitFor(() => expect(useKoharuStore.getState().hdrEnabled).toBe(false))
    await waitFor(() => expect(commands.setHdrEnabled).toHaveBeenCalledWith(false))
  })
})

describe('Official Batch API, dynamic provider Auto batching, and live model capabilities', () => {
  beforeEach(() => {
    localStorage.clear()
    useKoharuStore.setState({ settingsOpen: true, settingsTab: 'translation' })
  })

  const vertexModel: Model = {
    reference: 'vertexai/gemini-3.8-flash',
    name: 'Gemini 3.8 Flash',
    vendor: 'vertexai',
    images: true,
    tools: true,
    context_window: 1048576,
    max_output_tokens: 65536,
    reasoning: true,
    reasoning_levels: ['low', 'medium', 'high'],
    reasoning_default: 'high',
    reasoning_source: 'live',
    sampling: {
      mode: 'any',
      supported: ['temperature', 'top_p', 'max_tokens'],
      max_temperature: 2,
      default_temperature: null,
      default_top_p: null,
      default_top_k: null,
      default_min_p: null,
      default_repeat_penalty: null,
      default_frequency_penalty: null,
      default_presence_penalty: null,
    },
    safety_filters: ['default', 'off'],
    metadata_source: 'live',
    kind: null,
    local: false,
    input_price: 0.5,
    output_price: 3.0,
    batch_api: {
      supported: true,
      api_name: 'Vertex AI Batch Prediction',
      discount: '50% off',
      requires_gcs_bucket: true,
      max_requests: 200000,
      max_input_mb: 1024,
      unavailable_reason: null,
    },
    auto_batch: {
      provider_label: 'Google Vertex AI (Gemini)',
      remote_token_count: true,
      unified_context: false,
      max_images: 3000,
      max_texts: 200,
      max_request_mb: 18,
    },
  }

  const deepseekModel: Model = {
    ...vertexModel,
    reference: 'deepseek/deepseek-chat',
    name: 'DeepSeek Chat',
    vendor: 'deepseek',
    images: false,
    batch_api: {
      supported: false,
      api_name: null,
      discount: null,
      requires_gcs_bucket: false,
      max_requests: null,
      max_input_mb: null,
      unavailable_reason:
        'DeepSeek does not offer an asynchronous Batch API; uses real-time batching with off-peak discounts.',
    },
    auto_batch: {
      provider_label: 'DeepSeek API',
      remote_token_count: false,
      unified_context: true,
      max_images: null,
      max_texts: 120,
      max_request_mb: 8,
    },
  }

  it('uses Official Batch API + shows GCS bucket + greys out standard batching when supported', async () => {
    const user = userEvent.setup()
    const defaults = makeDefaults()
    const prefs: Preferences = {
      ...defaults,
      pipeline: {
        ...defaults.pipeline,
        translator: {
          ...defaults.pipeline.translator,
          model: 'vertexai/gemini-3.8-flash',
          use_batch_api: true,
          batching: { mode: 'auto' },
        },
      },
    }
    const saveSpy = vi.spyOn(commands, 'savePreferences').mockImplementation(async (next) => next)
    renderSettings(prefs, defaults, [{ name: 'vertexai', connected: true }], [vertexModel])

    const batchToggle = await screen.findByRole('switch', { name: 'Official Batch API' })
    expect(batchToggle).not.toHaveAttribute('aria-disabled', 'true')
    expect(batchToggle).toBeChecked()
    expect(screen.getAllByText(/Vertex AI Batch Prediction/).length).toBeGreaterThanOrEqual(1)

    // Standard batching dropdown is disabled/greyed out while Official Batch API is active
    expect(screen.getByRole('combobox', { name: 'Standard batching mode' })).toBeDisabled()

    const bucketInput = await screen.findByLabelText('Cloud Storage bucket')
    await user.type(bucketInput, 'gs://manga-batch/koharu{Enter}')
    await waitFor(() =>
      expect(saveSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          providers: expect.objectContaining({
            vertexai: expect.objectContaining({
              batch_bucket: 'gs://manga-batch/koharu',
            }),
          }),
        }),
      ),
    )
  })

  it('greys out Official Batch API and keeps dynamic provider Auto batching active when unsupported', async () => {
    const defaults = makeDefaults()
    const prefs: Preferences = {
      ...defaults,
      pipeline: {
        ...defaults.pipeline,
        translator: {
          ...defaults.pipeline.translator,
          model: 'deepseek/deepseek-chat',
          use_batch_api: true,
          batching: { mode: 'auto' },
        },
      },
    }
    renderSettings(prefs, defaults, [{ name: 'deepseek', connected: true }], [deepseekModel])

    const batchToggle = await screen.findByRole('switch', { name: 'Official Batch API' })
    expect(batchToggle).toHaveAttribute('aria-disabled', 'true')
    expect(batchToggle).not.toBeChecked()

    // Standard batching dropdown stays enabled and shows detected DeepSeek policy
    expect(screen.getByRole('combobox', { name: 'Standard batching mode' })).toBeEnabled()
    expect(screen.getByText(/DeepSeek API/)).toBeInTheDocument()
  })

  it('adapts Translation controls from live model metadata for Vertex Gemini Helium', async () => {
    const user = userEvent.setup()
    const defaults = makeDefaults()
    const heliumModel: Model = {
      reference: 'vertexai/gemini-helium',
      name: 'Gemini Helium',
      vendor: 'vertexai',
      images: true,
      tools: true,
      context_window: 1048576,
      max_output_tokens: 65536,
      reasoning: true,
      reasoning_levels: ['minimal', 'low', 'medium', 'high', 'xhigh'],
      reasoning_default: 'high',
      reasoning_source: 'live',
      sampling: {
        mode: 'never',
        supported: ['max_tokens'],
        max_temperature: null,
        default_temperature: null,
        default_top_p: null,
        default_top_k: null,
        default_min_p: null,
        default_repeat_penalty: null,
        default_frequency_penalty: null,
        default_presence_penalty: null,
      },
      safety_filters: [
        'default',
        'off',
        'block_only_high',
        'block_medium_and_above',
        'block_low_and_above',
      ],
      metadata_source: 'live',
      kind: null,
      local: false,
      input_price: 1.5,
      output_price: 7.5,
      batch_api: vertexModel.batch_api,
      auto_batch: vertexModel.auto_batch,
    }
    const prefs: Preferences = {
      ...defaults,
      pipeline: {
        ...defaults.pipeline,
        translator: {
          ...defaults.pipeline.translator,
          model: 'vertexai/gemini-helium',
        },
      },
    }
    renderSettings(prefs, defaults, [{ name: 'vertexai', connected: true }], [heliumModel])

    expect(await screen.findByText('Context: 1,048,576 tokens')).toBeInTheDocument()
    expect(screen.getByText('Max output: 65,536 tokens')).toBeInTheDocument()
    expect(screen.getByText('Live')).toBeInTheDocument()
    expect(
      screen.getByText('Live supported levels: minimal, low, medium, high, xhigh'),
    ).toBeInTheDocument()
    expect(
      screen.getByText('This model ignores custom sampling overrides (temperature, top-p, top-k).'),
    ).toBeInTheDocument()
    // Temperature is hidden when sampling.mode is 'never', while Max tokens / page stays visible
    expect(screen.queryByLabelText('Temperature')).not.toBeInTheDocument()
    expect(screen.getByLabelText('Max tokens / page')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Safety filter' })).toBeInTheDocument()

    // Live refresh button invokes commands.refreshModels
    const refreshSpy = vi.spyOn(commands, 'refreshModels').mockResolvedValue([heliumModel])
    await user.click(screen.getByRole('button', { name: 'Refresh live models' }))
    await waitFor(() => expect(refreshSpy).toHaveBeenCalled())
  })
})
