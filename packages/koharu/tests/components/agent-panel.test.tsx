import { QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ModelPicker } from '@/components/controls/ModelPicker'
import { AgentPanel } from '@/components/editor/AgentPanel'
import { SettingsPage } from '@/components/preferences/SettingsPage'
import { useConversation } from '@/lib/agent'
import { modelsKey, preferencesKey, queryClient, vendorsKey } from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { commands, type Model, type Preferences, type Vendor } from '@koharu/ipc/protocol'
import { TooltipProvider } from '@koharu/ui/components/tooltip'

vi.mock('@koharu/ipc/protocol', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@koharu/ipc/protocol')>()
  return {
    ...actual,
    Channel: class<T> {
      onmessage: ((message: T) => void) | null = null
    },
  }
})
vi.mock('@tauri-apps/plugin-opener', () => ({
  openUrl: vi.fn(async () => undefined),
}))

function makeModel(
  model: Pick<Model, 'reference' | 'name' | 'vendor' | 'images' | 'tools'>,
): Model {
  return {
    ...model,
    context_window: null,
    max_output_tokens: null,
    reasoning: false,
    reasoning_levels: [],
    reasoning_default: null,
    reasoning_source: 'none',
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
    safety_filters: [],
    metadata_source: 'catalog',
    kind: null,
    local: false,
    input_price: null,
    output_price: null,
    batch_api: {
      supported: false,
      api_name: null,
      discount: null,
      requires_gcs_bucket: false,
      max_requests: null,
      max_input_mb: null,
      unavailable_reason: null,
    },
    auto_batch: {
      provider_label: model.vendor,
      remote_token_count: false,
      unified_context: true,
      max_images: null,
      max_texts: 120,
      max_request_mb: null,
    },
  }
}

function defaultPreferences(): Preferences {
  return {
    pipeline: {},
    renderer: {},
    agent: { model: null, reasoning: null },
    providers: {},
  }
}

function defaultVendors(): Vendor[] {
  return [
    { name: 'anthropic', connected: false },
    { name: 'gcp.gemini', connected: false },
    { name: 'vertexai', connected: false },
    { name: 'deepseek', connected: false },
    { name: 'chatgpt', connected: false },
  ]
}

function renderPanel(preferences = defaultPreferences(), models: Model[] = []) {
  queryClient.setQueryData(preferencesKey, preferences)
  queryClient.setQueryData(modelsKey, models)
  queryClient.setQueryData(vendorsKey, defaultVendors())
  return render(
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <AgentPanel />
      </TooltipProvider>
    </QueryClientProvider>,
  )
}

describe('AgentPanel quick-connect', () => {
  beforeEach(() => {
    useConversation.setState({ turns: [], prompt: '', running: null })
  })

  it('connects Anthropic inline and auto-selects a tool-capable Claude model', async () => {
    const user = userEvent.setup()
    const setApiKey = vi.spyOn(commands, 'setApiKey').mockResolvedValue(null)
    const listVendors = vi
      .spyOn(commands, 'listVendors')
      .mockResolvedValue(
        defaultVendors().map((v) => (v.name === 'anthropic' ? { ...v, connected: true } : v)),
      )
    const claudeModel = makeModel({
      reference: 'anthropic/claude-sonnet-4-6',
      name: 'Claude Sonnet 4.6',
      vendor: 'anthropic',
      images: true,
      tools: true,
    })
    vi.spyOn(commands, 'listModels').mockResolvedValue([claudeModel])
    const savePreferences = vi
      .spyOn(commands, 'savePreferences')
      .mockImplementation(async (next) => next)

    renderPanel()

    await user.click(screen.getByRole('button', { name: /Anthropic/i }))
    await user.type(screen.getByLabelText('Anthropic credential'), 'sk-ant-test')
    await user.click(screen.getByRole('button', { name: 'Connect' }))

    await waitFor(() => expect(setApiKey).toHaveBeenCalledWith('anthropic', 'sk-ant-test'))
    await waitFor(() =>
      expect(savePreferences).toHaveBeenCalledWith(
        expect.objectContaining({
          agent: expect.objectContaining({ model: 'anthropic/claude-sonnet-4-6' }),
        }),
      ),
    )
    expect(listVendors).toHaveBeenCalled()
  })

  it('connects Vertex AI with service account JSON, auto-filling project ID and listing models', async () => {
    const user = userEvent.setup()
    const setApiKey = vi.spyOn(commands, 'setApiKey').mockResolvedValue(null)
    vi.spyOn(commands, 'listVendors').mockResolvedValue(
      defaultVendors().map((v) => (v.name === 'vertexai' ? { ...v, connected: true } : v)),
    )
    const vertexModels: Model[] = [
      makeModel({
        reference: 'vertexai/gemini-2.5-flash',
        name: 'Gemini 2.5 Flash',
        vendor: 'vertexai',
        images: true,
        tools: true,
      }),
      makeModel({
        reference: 'vertexai/claude-sonnet-4-6@default',
        name: 'Claude Sonnet 4.6',
        vendor: 'vertexai',
        images: true,
        tools: true,
      }),
      makeModel({
        reference: 'vertexai/deepseek-ai/deepseek-v3.2-maas',
        name: 'DeepSeek V3.2',
        vendor: 'vertexai',
        images: false,
        tools: true,
      }),
    ]
    vi.spyOn(commands, 'listModels').mockResolvedValue(vertexModels)
    const savePreferences = vi
      .spyOn(commands, 'savePreferences')
      .mockImplementation(async (next) => next)

    renderPanel()

    await user.click(screen.getByRole('button', { name: /Google Vertex AI/i }))
    const saJson = JSON.stringify({
      type: 'service_account',
      project_id: 'manga-gcp',
      client_email: 'bot@manga-gcp.iam.gserviceaccount.com',
      private_key: 'test',
    })
    // Paste JSON cleanly without userEvent interpreting `{` as key syntax.
    await user.click(screen.getByLabelText('Google Vertex AI credential'))
    await user.paste(saJson)
    await user.click(screen.getByRole('button', { name: 'Connect' }))

    await waitFor(() => expect(setApiKey).toHaveBeenCalledWith('vertexai', saJson))
    await waitFor(() =>
      expect(savePreferences).toHaveBeenCalledWith(
        expect.objectContaining({
          providers: expect.objectContaining({
            vertexai: expect.objectContaining({ project: 'manga-gcp' }),
          }),
        }),
      ),
    )
    await waitFor(() =>
      expect(savePreferences).toHaveBeenCalledWith(
        expect.objectContaining({
          agent: expect.objectContaining({ model: 'vertexai/gemini-2.5-flash' }),
        }),
      ),
    )
  })

  it('opens Settings directly on the Providers tab from All providers', async () => {
    const user = userEvent.setup()
    renderPanel()

    await user.click(screen.getByRole('button', { name: /All providers/i }))

    expect(useKoharuStore.getState().settingsOpen).toBe(true)
    expect(useKoharuStore.getState().settingsTab).toBe('providers')
  })

  it('signs in with Google from Google Gemini quick-connect and selects a Gemini model', async () => {
    const user = userEvent.setup()
    const signIn = vi.spyOn(commands, 'signIn').mockResolvedValue(null)
    vi.spyOn(commands, 'listVendors').mockResolvedValue(
      defaultVendors().map((v) => (v.name === 'gcp.gemini' ? { ...v, connected: true } : v)),
    )
    vi.spyOn(commands, 'listModels').mockResolvedValue([
      makeModel({
        reference: 'gcp.gemini/gemini-2.5-pro',
        name: 'Gemini 2.5 Pro',
        vendor: 'gcp.gemini',
        images: true,
        tools: true,
      }),
    ])
    const savePreferences = vi
      .spyOn(commands, 'savePreferences')
      .mockImplementation(async (next) => next)

    renderPanel()

    await user.click(screen.getByRole('button', { name: /Google Gemini/i }))
    await user.click(screen.getByRole('button', { name: /Sign in to Google Gemini/i }))

    await waitFor(() => expect(signIn).toHaveBeenCalledWith('gcp.gemini', expect.anything()))
    await waitFor(() =>
      expect(savePreferences).toHaveBeenCalledWith(
        expect.objectContaining({
          agent: expect.objectContaining({ model: 'gcp.gemini/gemini-2.5-pro' }),
        }),
      ),
    )
  })

  it('stores Desktop OAuth client JSON under google-oauth-client and starts Google sign-in', async () => {
    const user = userEvent.setup()
    const setApiKey = vi.spyOn(commands, 'setApiKey').mockResolvedValue(null)
    const signIn = vi.spyOn(commands, 'signIn').mockResolvedValue(null)
    vi.spyOn(commands, 'listVendors').mockResolvedValue(
      defaultVendors().map((v) => (v.name === 'vertexai' ? { ...v, connected: true } : v)),
    )
    vi.spyOn(commands, 'listModels').mockResolvedValue([
      makeModel({
        reference: 'vertexai/gemini-3.8-flash',
        name: 'Gemini 3.8 Flash',
        vendor: 'vertexai',
        images: true,
        tools: true,
      }),
    ])
    const savePreferences = vi
      .spyOn(commands, 'savePreferences')
      .mockImplementation(async (next) => next)

    renderPanel()

    await user.click(screen.getByRole('button', { name: /Google Vertex AI/i }))
    const oauthClientJson = JSON.stringify({
      installed: {
        client_id: '123.apps.googleusercontent.com',
        client_secret: 'secret',
        project_id: 'oauth-gcp-project',
      },
    })
    await user.click(screen.getByLabelText('Google Vertex AI credential'))
    await user.paste(oauthClientJson)
    await user.click(screen.getByRole('button', { name: 'Connect' }))

    await waitFor(() =>
      expect(setApiKey).toHaveBeenCalledWith('google-oauth-client', oauthClientJson),
    )
    await waitFor(() =>
      expect(savePreferences).toHaveBeenCalledWith(
        expect.objectContaining({
          providers: expect.objectContaining({
            vertexai: expect.objectContaining({ project: 'oauth-gcp-project' }),
          }),
        }),
      ),
    )
    await waitFor(() => expect(signIn).toHaveBeenCalledWith('vertexai', expect.anything()))
  })

  it('lets users start directly from already-configured providers in QuickConnectCard', async () => {
    const user = userEvent.setup()
    const savePreferences = vi
      .spyOn(commands, 'savePreferences')
      .mockImplementation(async (next) => next)
    const models = [
      makeModel({
        reference: 'gcp.gemini/gemini-3-flash',
        name: 'Gemini 3 Flash',
        vendor: 'gcp.gemini',
        images: true,
        tools: true,
      }),
      makeModel({
        reference: 'vertexai/claude-sonnet-4-6@default',
        name: 'Claude Sonnet 4.6',
        vendor: 'vertexai',
        images: true,
        tools: true,
      }),
    ]
    queryClient.setQueryData(preferencesKey, defaultPreferences())
    queryClient.setQueryData(modelsKey, models)
    queryClient.setQueryData(
      vendorsKey,
      defaultVendors().map((v) =>
        v.name === 'gcp.gemini' || v.name === 'vertexai' ? { ...v, connected: true } : v,
      ),
    )

    render(
      <QueryClientProvider client={queryClient}>
        <TooltipProvider>
          <AgentPanel />
        </TooltipProvider>
      </QueryClientProvider>,
    )

    await user.click(screen.getByRole('button', { name: 'Use Gemini 3 Flash' }))
    await waitFor(() =>
      expect(savePreferences).toHaveBeenCalledWith(
        expect.objectContaining({
          agent: expect.objectContaining({ model: 'gcp.gemini/gemini-3-flash' }),
        }),
      ),
    )
  })

  it('does not treat a cancelled Google sign-in as connected and shows Sign out when configured', async () => {
    const user = userEvent.setup()
    const deferred = Promise.withResolvers<null>()
    vi.spyOn(commands, 'signIn').mockReturnValue(deferred.promise)
    const stopSignIn = vi.spyOn(commands, 'stopSignIn').mockResolvedValue(null)
    vi.spyOn(commands, 'listVendors').mockResolvedValue(defaultVendors())
    vi.spyOn(commands, 'listModels').mockResolvedValue([])
    const savePreferences = vi
      .spyOn(commands, 'savePreferences')
      .mockImplementation(async (next) => next)

    renderPanel()

    await user.click(screen.getByRole('button', { name: /Google Gemini/i }))
    await user.click(screen.getByRole('button', { name: /Sign in to Google Gemini/i }))
    await user.click(await screen.findByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(stopSignIn).toHaveBeenCalled())
    deferred.resolve(null)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /Sign in to Google Gemini/i })).toBeInTheDocument(),
    )
    expect(savePreferences).not.toHaveBeenCalled()
  })
})

describe('Gemini provider settings and model search', () => {
  it('refreshes vendors and Gemini models even if switching to Pipeline tab before setApiKey settles', async () => {
    const user = userEvent.setup()
    useKoharuStore.setState({ settingsOpen: true, settingsTab: 'providers' })

    const setApiKeyDeferred = Promise.withResolvers<null>()
    const setApiKey = vi.spyOn(commands, 'setApiKey').mockReturnValue(setApiKeyDeferred.promise)
    vi.spyOn(commands, 'getPreferences').mockResolvedValue(defaultPreferences())
    vi.spyOn(commands, 'getDefaultPreferences').mockResolvedValue(defaultPreferences())

    let connected = false
    vi.spyOn(commands, 'listVendors').mockImplementation(async () =>
      defaultVendors().map((v) => (v.name === 'gcp.gemini' ? { ...v, connected } : v)),
    )
    const listModels = vi.spyOn(commands, 'listModels').mockImplementation(async () =>
      connected
        ? [
            makeModel({
              reference: 'gcp.gemini/gemini-2.5-flash',
              name: 'Gemini 2.5 Flash',
              vendor: 'gcp.gemini',
              images: true,
              tools: true,
            }),
          ]
        : [],
    )

    render(
      <QueryClientProvider client={queryClient}>
        <TooltipProvider>
          <SettingsPage />
        </TooltipProvider>
      </QueryClientProvider>,
    )

    const input = await screen.findByLabelText('Google Gemini credential')
    await user.click(input)
    await user.paste('AIzaSy-valid-test-key')

    // Switch to Pipeline tab while setApiKey is still pending, unmounting ProviderPreferences.
    await user.click(screen.getByRole('tab', { name: 'Pipeline' }))
    await waitFor(() =>
      expect(setApiKey).toHaveBeenCalledWith('gcp.gemini', 'AIzaSy-valid-test-key'),
    )

    connected = true
    setApiKeyDeferred.resolve(null)

    await waitFor(() => {
      const cached = queryClient.getQueryData<Model[]>(modelsKey) ?? []
      expect(cached.some((m) => m.reference === 'gcp.gemini/gemini-2.5-flash')).toBe(true)
    })
    expect(listModels).toHaveBeenCalled()
  })

  it('finds Google Gemini models when searching by provider display name', async () => {
    const user = userEvent.setup()
    vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(288)
    vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(256)
    const onSelect = vi.fn()
    render(
      <ModelPicker
        value={null}
        models={[
          makeModel({
            reference: 'gcp.gemini/gemini-2.5-flash',
            name: 'Gemini 2.5 Flash',
            vendor: 'gcp.gemini',
            images: true,
            tools: true,
          }),
          makeModel({
            reference: 'openai/gpt-5',
            name: 'GPT-5',
            vendor: 'openai',
            images: true,
            tools: true,
          }),
        ]}
        onSelect={onSelect}
      />,
    )

    await user.type(screen.getByRole('combobox'), 'google')
    expect(await screen.findByText('Gemini 2.5 Flash')).toBeInTheDocument()
    expect(screen.queryByText('GPT-5')).not.toBeInTheDocument()
  })
})
