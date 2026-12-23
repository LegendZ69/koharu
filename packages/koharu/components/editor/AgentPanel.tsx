'use client'

import { useMutation } from '@tanstack/react-query'
import { Channel } from '@tauri-apps/api/core'
import {
  ArrowUp,
  Bot,
  Check,
  ChevronDown,
  ChevronRight,
  KeyRound,
  Settings,
  Square,
  SquarePen,
  X,
} from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'

import { Choice } from '@/components/controls/Choice'
import { Markdown } from '@/components/controls/Markdown'
import { ModelPicker } from '@/components/controls/ModelPicker'
import {
  GoogleFields,
  KeyField,
  SignInField,
  patchProviderEndpoint,
} from '@/components/preferences/ProviderPreferences'
import { useConversation, type Part, type Turn } from '@/lib/agent'
import { modelName, REASONING } from '@/lib/models'
import {
  modelsKey,
  preferencesKey,
  queryClient,
  send,
  useModels,
  usePreferences,
  useSavePreferences,
  useVendors,
} from '@/lib/queries'
import { useKoharuStore } from '@/lib/store'
import { vendorName, vendorTraits } from '@/lib/vendors'
import {
  commands,
  type AgentConfig,
  type AgentEvent,
  type Endpoint,
  type Event,
  type Model,
  type Preferences,
  type Vendor,
} from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  Collapsible,
  CollapsibleContent,
  CollapsibleTrigger,
} from '@koharu/ui/components/collapsible'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { Spinner } from '@koharu/ui/components/spinner'
import { Textarea } from '@koharu/ui/components/textarea'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'
import { cn } from '@koharu/ui/lib/utils'

const QUICK_PROVIDERS = [
  { name: 'anthropic', subtitle: 'Claude' },
  { name: 'gcp.gemini', subtitle: null },
  { name: 'vertexai', subtitle: 'Gemini · Claude · DeepSeek' },
  { name: 'deepseek', subtitle: null },
  { name: 'chatgpt', subtitle: 'Codex' },
] as const

/** Picks a sensible default tool-capable model from `vendor` after quick-connecting it. */
function pickDefaultModel(models: Model[], vendor: string): Model | undefined {
  const candidates = models.filter((candidate) => candidate.tools && candidate.vendor === vendor)
  if (candidates.length === 0) return undefined
  const preferred: Record<string, RegExp[]> = {
    anthropic: [/claude-sonnet-4-6/, /claude-sonnet-5/, /claude-opus-4-6/, /claude-sonnet/],
    'gcp.gemini': [/gemini-4/, /gemini-3/, /gemini-2\.5-pro/, /gemini-2\.5-flash/],
    vertexai: [/gemini-4/, /gemini-3/, /gemini-2\.5-flash/, /claude-sonnet-4-6/],
    deepseek: [/deepseek-chat/, /deepseek-v4-flash/, /deepseek-flash/],
    chatgpt: [/gpt-6/, /gpt-5/],
  }
  for (const pattern of preferred[vendor] ?? []) {
    const match = candidates.find((candidate) => pattern.test(candidate.reference))
    if (match) return match
  }
  return candidates[0]
}

/** The in-app agent's conversation about the open project, as Claude Desktop and Codex lay a chat
 * out: the user's messages in bubbles, the agent's replies as plain text with its thinking and
 * tool calls folded beside them, and a composer holding the model, its reasoning, and New chat. */
export function AgentPanel() {
  const { t } = useTranslation()
  const { turns, prompt, running } = useConversation()
  const shown = useKoharuStore((state) => state.panel === 'agent')
  const setSettingsOpen = useKoharuStore((state) => state.setSettingsOpen)
  const [choosing, setChoosing] = useState(false)
  const [showConnect, setShowConnect] = useState(false)
  const busy = turns.some((turn) => turn.role === 'assistant' && turn.state === 'running')
  const modelsQuery = useModels()
  const models = (modelsQuery.data ?? []).filter((model) => model.tools)
  const vendors = useVendors().data ?? []
  const preferences = usePreferences().data
  const save = useSavePreferences()
  const list = useRef<HTMLDivElement>(null)
  // Whether the transcript follows what arrives: until the user scrolls up from its end.
  const following = useRef(true)
  const reset = useMutation({
    mutationFn: () => commands.resetAgent(),
    onSettled: () => {
      useConversation.setState({ turns: [] })
      following.current = true
    },
  })

  // Hidden behind another tab it has nowhere to scroll, so it catches up once shown.
  useEffect(() => {
    const viewport = list.current
    if (viewport && following.current) viewport.scrollTop = viewport.scrollHeight
  }, [turns, shown])

  if (!preferences) {
    return (
      <div className='grid min-h-0 flex-1 place-items-center p-6 text-[11px] text-muted-foreground'>
        {t('agent.loading')}
      </div>
    )
  }

  const config = preferences.agent
  const model = config.model ?? null
  const activeAgentModel = models.find((candidate) => candidate.reference === model) ?? null
  const agentReasoningLevels =
    (activeAgentModel?.reasoning_source === 'live' ||
      activeAgentModel?.reasoning_source === 'listed') &&
    activeAgentModel.reasoning_levels.length > 0
      ? activeAgentModel.reasoning_levels
      : [...REASONING]
  const agentReasoningChoices = Object.fromEntries([
    ['default', t('inference.providerDefault')],
    ...agentReasoningLevels.map((level) => [
      level,
      t(`reasoning.${level}`, { defaultValue: level }),
    ]),
  ])
  const picker =
    'h-6 w-auto max-w-36 min-w-0 gap-1 border-0 bg-transparent px-1.5 text-[11px] text-muted-foreground shadow-none hover:bg-muted hover:text-foreground dark:bg-transparent dark:hover:bg-muted'
  const showQuickConnect = !model || showConnect

  return (
    <div className='flex min-h-0 flex-1 flex-col'>
      <ScrollArea
        className='min-h-0 flex-1'
        viewportRef={list}
        viewportClassName='px-3 pt-3'
        onScrollCapture={() => {
          const viewport = list.current
          if (viewport) {
            following.current =
              viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 40
          }
        }}
      >
        {turns.length ? (
          <div className='grid gap-4 pb-3'>
            {turns.map((turn) =>
              turn.role === 'user' ? (
                <div
                  key={turn.id}
                  className='ml-auto max-w-[85%] rounded-2xl bg-muted px-3 py-2 text-xs leading-5 whitespace-pre-wrap select-text'
                >
                  {turn.text}
                </div>
              ) : (
                <AssistantTurn key={turn.id} turn={turn} />
              ),
            )}
          </div>
        ) : (
          <div className='grid min-h-72 content-center gap-4 px-2 py-4 text-center'>
            <div className='px-2'>
              <Bot className='mx-auto size-6 text-primary' />
              <h3 className='mt-3 text-sm font-semibold'>{t('agent.emptyTitle')}</h3>
              <p className='mx-auto mt-1.5 max-w-60 text-[11px] leading-4 text-muted-foreground'>
                {t('agent.emptyDescription')}
              </p>
            </div>
            {showQuickConnect ? (
              <QuickConnectCard
                vendors={vendors}
                models={models}
                activeModel={model}
                preferences={preferences}
                closable={Boolean(model)}
                onClose={() => setShowConnect(false)}
                onSelectModel={(reference) => {
                  saveConfig({ ...config, model: reference })
                  setShowConnect(false)
                }}
                onEndpointChange={(vendor, patch) => {
                  const latest =
                    queryClient.getQueryData<Preferences>(preferencesKey) ?? preferences
                  save.mutate({
                    ...latest,
                    providers: patchProviderEndpoint(latest.providers, vendor, patch),
                  })
                }}
                onConnected={(vendor) => void handleVendorConnected(vendor)}
                onOpenAllProviders={() => setSettingsOpen(true, 'providers')}
              />
            ) : (
              <div className='flex justify-center'>
                <Button
                  type='button'
                  variant='outline'
                  size='sm'
                  className='h-7 gap-1.5 text-[11px]'
                  onClick={() => setShowConnect(true)}
                >
                  <KeyRound className='size-3' />
                  {t('agent.connectProviders')}
                </Button>
              </div>
            )}
          </div>
        )}
      </ScrollArea>

      <div className='shrink-0 p-2.5'>
        <div className='rounded-2xl border border-input bg-background p-2 shadow-xs transition-colors focus-within:border-ring'>
          <Textarea
            id='agent-message'
            value={prompt}
            aria-label={t('agent.message')}
            placeholder={t('agent.placeholder')}
            className='max-h-40 min-h-10 resize-none border-0 bg-transparent px-1 py-0.5 text-xs leading-5 shadow-none focus-visible:ring-0 dark:bg-transparent'
            onChange={(event) => useConversation.setState({ prompt: event.target.value })}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault()
                void submit()
              }
            }}
          />
          <div className='flex min-w-0 items-center gap-0.5 pt-1'>
            <Popover
              open={choosing}
              onOpenChange={(next) => {
                setChoosing(next)
                if (next) void modelsQuery.refetch()
              }}
            >
              <PopoverTrigger
                type='button'
                aria-label={t('agent.model')}
                className={cn(
                  'flex items-center rounded-md outline-none focus-visible:ring-2 focus-visible:ring-ring/40 data-open:bg-muted data-open:text-foreground',
                  picker,
                )}
              >
                <span className='truncate'>
                  {(model && modelName(models, model)) || t('inference.noModel')}
                </span>
                <ChevronDown className='size-3.5 shrink-0' />
              </PopoverTrigger>
              <PopoverContent
                side='top'
                align='start'
                sideOffset={6}
                className='w-64 gap-0 overflow-hidden p-1'
              >
                <ModelPicker
                  value={model}
                  models={models}
                  loading={modelsQuery.isFetching}
                  onSelect={(next) => {
                    setChoosing(false)
                    saveConfig({ ...config, model: next })
                  }}
                />
                <div className='mt-1 border-t border-border/60 pt-1'>
                  <Button
                    type='button'
                    variant='ghost'
                    size='sm'
                    className='h-7 w-full justify-start gap-2 rounded-md px-2 text-[11px] font-normal text-muted-foreground hover:text-foreground'
                    onClick={() => {
                      setChoosing(false)
                      if (turns.length === 0) setShowConnect(true)
                      else setSettingsOpen(true, 'providers')
                    }}
                  >
                    <KeyRound className='size-3.5' />
                    {t('agent.connectProviders')}
                  </Button>
                </div>
              </PopoverContent>
            </Popover>
            <Choice
              size='sm'
              side='top'
              value={
                config.reasoning && config.reasoning in agentReasoningChoices
                  ? config.reasoning
                  : 'default'
              }
              choices={agentReasoningChoices}
              label={t('agent.reasoning')}
              className={picker}
              onChange={(reasoning) =>
                saveConfig({ ...config, reasoning: reasoning === 'default' ? null : reasoning })
              }
            />
            <div className='ml-auto flex shrink-0 items-center gap-1'>
              <Tooltip>
                <TooltipTrigger
                  render={
                    <Button
                      type='button'
                      variant='ghost'
                      size='icon-sm'
                      aria-label={t('agent.newChat')}
                      disabled={busy || turns.length === 0 || reset.isPending}
                      className='size-7 rounded-full text-muted-foreground hover:text-foreground'
                      onClick={() => reset.mutate()}
                    />
                  }
                >
                  <SquarePen className='size-3.5' />
                </TooltipTrigger>
                <TooltipContent side='top'>{t('agent.newChat')}</TooltipContent>
              </Tooltip>
              {busy ? (
                <Button
                  type='button'
                  size='icon-sm'
                  aria-label={t('agent.cancel')}
                  className='size-7 rounded-full'
                  onClick={cancel}
                >
                  <Square className='size-3 fill-current' />
                </Button>
              ) : (
                <Button
                  type='button'
                  size='icon-sm'
                  aria-label={t('agent.send')}
                  disabled={!prompt.trim() || !model}
                  className='size-7 rounded-full'
                  onClick={() => void submit()}
                >
                  <ArrowUp className='size-4' />
                </Button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  )

  function saveConfig(agent: AgentConfig) {
    const latest = queryClient.getQueryData<Preferences>(preferencesKey) ?? preferences
    if (latest) save.mutate({ ...latest, agent })
  }

  async function handleVendorConnected(vendor: string) {
    const fresh = await queryClient.fetchQuery({
      queryKey: modelsKey,
      queryFn: () => commands.listModels(),
    })
    const latest = queryClient.getQueryData<Preferences>(preferencesKey) ?? preferences
    if (!latest || latest.agent.model) return
    const picked = pickDefaultModel(fresh, vendor)
    if (picked) {
      save.mutate({ ...latest, agent: { ...latest.agent, model: picked.reference } })
      setShowConnect(false)
    }
  }

  function cancel() {
    if (running !== null) send(commands.stopAgent, running)
    useConversation.setState(({ turns }) => ({
      // A cancelled run tells nothing more.
      running: null,
      turns: turns.map((turn) =>
        turn.role === 'assistant' && turn.state === 'running'
          ? { ...turn, parts: settle(turn.parts), state: 'cancelled' }
          : turn,
      ),
    }))
  }

  async function submit() {
    const message = prompt.trim()
    if (!message || busy || !model) return
    const assistant = crypto.randomUUID()
    following.current = true
    useConversation.setState(({ turns }) => ({
      prompt: '',
      turns: [
        ...turns,
        { id: crypto.randomUUID(), role: 'user', text: message },
        { id: assistant, role: 'assistant', parts: [], state: 'running' },
      ],
    }))
    // A run can end before its id arrives.
    let settled = false

    const channel = new Channel<AgentEvent>()
    channel.onmessage = (update) => {
      if (update.type === 'event') {
        updateAssistant((turn) => ({ ...turn, parts: told(turn.parts, update.event) }))
        return
      }
      settled = true
      useConversation.setState({ running: null })
      updateAssistant((turn) =>
        update.type === 'completed'
          ? {
              ...turn,
              // A provider that doesn't stream tells its answer only at the end.
              parts: turn.parts.some((part) => part.type === 'text')
                ? settle(turn.parts)
                : [...settle(turn.parts), { type: 'text', text: update.answer }],
              state: 'done',
            }
          : { ...turn, parts: settle(turn.parts), state: 'failed', error: update.error },
      )
    }
    try {
      const run = await commands.runAgent(message, channel)
      if (!settled) useConversation.setState({ running: run })
    } catch (error) {
      updateAssistant((turn) => ({
        ...turn,
        parts: settle(turn.parts),
        state: 'failed',
        error: error instanceof Error ? error.message : t('agent.failed'),
      }))
      useConversation.setState({ running: null })
    }

    function updateAssistant(
      update: (turn: Extract<Turn, { role: 'assistant' }>) => Extract<Turn, { role: 'assistant' }>,
    ) {
      useConversation.setState(({ turns }) => ({
        turns: turns.map((turn) =>
          turn.id === assistant && turn.role === 'assistant' && turn.state === 'running'
            ? update(turn)
            : turn,
        ),
      }))
    }
  }
}

/** Inline provider quick-connect card for the Agent panel: lets the user connect Claude, Gemini,
 * Vertex AI, DeepSeek, or ChatGPT directly without leaving the editor, or jump to all providers. */
function QuickConnectCard({
  vendors,
  models,
  activeModel,
  preferences,
  closable,
  onClose,
  onSelectModel,
  onEndpointChange,
  onConnected,
  onOpenAllProviders,
}: {
  vendors: Vendor[]
  models: Model[]
  activeModel: string | null
  preferences: Preferences
  closable: boolean
  onClose: () => void
  onSelectModel: (reference: string) => void
  onEndpointChange: (vendor: string, patch: Endpoint) => void
  onConnected: (vendor: string) => void
  onOpenAllProviders: () => void
}) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState<string | null>(null)
  const statusByName = new Map(vendors.map((vendor) => [vendor.name, vendor]))
  const readyModel = !activeModel
    ? (QUICK_PROVIDERS.map(({ name }) =>
        statusByName.get(name)?.connected ? pickDefaultModel(models, name) : undefined,
      ).find((candidate): candidate is Model => Boolean(candidate)) ??
      vendors
        .filter((vendor) => vendor.connected)
        .map((vendor) => pickDefaultModel(models, vendor.name))
        .find((candidate): candidate is Model => Boolean(candidate)))
    : undefined

  return (
    <div className='min-w-0 rounded-xl border border-border/80 bg-background/70 text-left'>
      <div className='flex items-center justify-between gap-2 border-b border-border/60 px-3 py-2'>
        <span className='truncate text-[11px] font-semibold'>{t('agent.connectTitle')}</span>
        {closable && (
          <Button
            type='button'
            variant='ghost'
            size='icon-sm'
            aria-label={t('common.cancel')}
            className='size-5 shrink-0 text-muted-foreground hover:text-foreground'
            onClick={onClose}
          >
            <X className='size-3' />
          </Button>
        )}
      </div>
      {readyModel && (
        <div className='border-b border-border/60 bg-muted/20 px-3 py-2'>
          <Button
            type='button'
            size='sm'
            className='h-7 w-full gap-1.5 text-[11px]'
            onClick={() => onSelectModel(readyModel.reference)}
          >
            <Bot className='size-3.5 shrink-0' />
            <span className='truncate'>{t('agent.useModel', { model: readyModel.name })}</span>
          </Button>
        </div>
      )}
      <div className='divide-y divide-border/60'>
        {QUICK_PROVIDERS.map(({ name, subtitle }) => {
          const vendor = statusByName.get(name) ?? { name, connected: false }
          const traits = vendorTraits[name] ?? {}
          const open = expanded === name
          const title = vendorName(name, t)
          const defaultModel = vendor.connected ? pickDefaultModel(models, name) : undefined
          return (
            <div key={name} className='min-w-0'>
              <button
                type='button'
                aria-expanded={open}
                className='flex w-full min-w-0 items-center gap-2 px-3 py-2 text-left transition-colors outline-none hover:bg-muted/60 focus-visible:ring-2 focus-visible:ring-ring/40'
                onClick={() => setExpanded(open ? null : name)}
              >
                <div className='min-w-0 flex-1'>
                  <div className='truncate text-[11px] font-medium text-foreground'>{title}</div>
                  {subtitle && (
                    <div className='truncate text-[10px] text-muted-foreground'>{subtitle}</div>
                  )}
                </div>
                {vendor.connected && (
                  <span className='inline-flex shrink-0 items-center gap-1 rounded-full bg-emerald-500/10 px-1.5 py-0.5 text-[9px] font-medium text-emerald-600 dark:text-emerald-400'>
                    <Check className='size-2.5' />
                    {t('settings.providers.configured')}
                  </span>
                )}
                <ChevronRight
                  className={cn(
                    'size-3.5 shrink-0 text-muted-foreground transition-transform',
                    open && 'rotate-90',
                  )}
                />
              </button>
              {open && (
                <div className='border-t border-border/40 bg-muted/25 px-3 py-2.5'>
                  {defaultModel && defaultModel.reference !== activeModel && (
                    <Button
                      type='button'
                      size='sm'
                      variant='secondary'
                      className='mb-2 h-7 w-full gap-1.5 text-[11px]'
                      onClick={() => onSelectModel(defaultModel.reference)}
                    >
                      <Bot className='size-3.5 shrink-0' />
                      <span className='truncate'>
                        {t('agent.useModel', { model: defaultModel.name })}
                      </span>
                    </Button>
                  )}
                  {traits.signsIn ? (
                    <SignInField
                      vendor={vendor}
                      compact
                      onConnected={() => {
                        setExpanded(null)
                        onConnected(name)
                      }}
                    />
                  ) : traits.googleAuth ? (
                    <GoogleFields
                      vendor={vendor}
                      endpoint={preferences.providers[name]}
                      showProjectLocation={Boolean(traits.vertex)}
                      compact
                      onEndpointChange={(patch) => onEndpointChange(name, patch)}
                      onConnected={() => {
                        setExpanded(null)
                        onConnected(name)
                      }}
                    />
                  ) : (
                    <KeyField
                      vendor={vendor}
                      compact
                      onConnected={() => {
                        setExpanded(null)
                        onConnected(name)
                      }}
                    />
                  )}
                </div>
              )}
            </div>
          )
        })}
      </div>
      <div className='border-t border-border/60 p-1'>
        <Button
          type='button'
          variant='ghost'
          size='sm'
          className='h-7 w-full justify-start gap-2 rounded-lg px-2 text-[11px] font-normal text-muted-foreground hover:text-foreground'
          onClick={onOpenAllProviders}
        >
          <Settings className='size-3.5' />
          {t('agent.allProviders')}
        </Button>
      </div>
    </div>
  )
}

/** `parts` with `event` told: text and reasoning run on in their part, and a tool's end settles
 * its call. Text or a tool ends the thinking before it. */
function told(parts: Part[], event: Event): Part[] {
  const last = parts.at(-1)
  switch (event.type) {
    case 'text':
      return last?.type === 'text'
        ? [...parts.slice(0, -1), { ...last, text: last.text + event.delta }]
        : [...settle(parts), { type: 'text', text: event.delta }]
    case 'reasoning':
      return last?.type === 'thinking' && last.ended === null
        ? [...parts.slice(0, -1), { ...last, text: last.text + event.delta }]
        : [...parts, { type: 'thinking', text: event.delta, started: Date.now(), ended: null }]
    case 'tool_started':
      return [
        ...settle(parts),
        {
          type: 'tool',
          tool: event.tool,
          arguments: event.arguments,
          state: 'running',
          error: null,
        },
      ]
    case 'tool_finished': {
      const at = parts.findLastIndex(
        (part) => part.type === 'tool' && part.tool === event.tool && part.state === 'running',
      )
      return at < 0
        ? parts
        : parts.map((part, index) =>
            index === at && part.type === 'tool'
              ? { ...part, state: event.error ? 'failed' : 'done', error: event.error }
              : part,
          )
    }
  }
}

/** `parts` with their thinking ended, as when the run moves on from it or ends. */
function settle(parts: Part[]): Part[] {
  return parts.map((part) =>
    part.type === 'thinking' && part.ended === null ? { ...part, ended: Date.now() } : part,
  )
}

/** The agent's turn: its parts in order, then how it ended when not with its answer. */
function AssistantTurn({ turn }: { turn: Extract<Turn, { role: 'assistant' }> }) {
  const { t } = useTranslation()
  const last = turn.parts.at(-1)
  // Something is on its way when nothing shows going on already.
  const waiting =
    turn.state === 'running' &&
    (last === undefined ||
      (last.type === 'tool' && last.state !== 'running') ||
      (last.type === 'thinking' && last.ended !== null))
  return (
    <div className='grid min-w-0 gap-2'>
      {turn.parts.map((part, index) =>
        part.type === 'text' ? (
          <Markdown key={index} className='text-foreground select-text'>
            {part.text}
          </Markdown>
        ) : part.type === 'thinking' ? (
          <Fold
            key={index}
            label={
              part.ended === null
                ? t('agent.thinking')
                : t('agent.thought', {
                    seconds: Math.max(1, Math.round((part.ended - part.started) / 1000)),
                  })
            }
            active={part.ended === null}
          >
            <p className='text-[11px] leading-4 whitespace-pre-wrap text-muted-foreground select-text'>
              {part.text}
            </p>
          </Fold>
        ) : (
          <Fold
            key={index}
            icon={
              part.state === 'running' ? (
                <Spinner className='size-3' />
              ) : part.state === 'done' ? (
                <Check className='size-3 text-emerald-600 dark:text-emerald-400' />
              ) : (
                <X className='size-3 text-destructive' />
              )
            }
            label={t(
              part.state === 'running'
                ? 'agent.using'
                : part.state === 'done'
                  ? 'agent.used'
                  : 'agent.toolFailed',
              { tool: part.tool },
            )}
          >
            <pre className='max-h-40 overflow-auto rounded-md bg-muted p-2 font-mono text-[10px] leading-4 whitespace-pre-wrap text-muted-foreground select-text'>
              {JSON.stringify(part.arguments, null, 2)}
            </pre>
            {part.error && (
              <p className='mt-1 text-[11px] leading-4 text-destructive select-text'>
                {part.error}
              </p>
            )}
          </Fold>
        ),
      )}
      {waiting && (
        <p className='animate-pulse text-[11px] text-muted-foreground'>{t('agent.working')}</p>
      )}
      {turn.state === 'failed' && (
        <p className='text-xs leading-5 text-destructive select-text'>
          {turn.error || t('agent.failed')}
        </p>
      )}
      {turn.state === 'cancelled' && (
        <p className='text-[11px] text-muted-foreground'>{t('agent.cancelled')}</p>
      )}
    </div>
  )
}

/** A folded row of the agent's turn, as Claude folds its thinking and tool calls: its label, and
 * what it holds once opened. */
function Fold({
  icon,
  label,
  active = false,
  children,
}: {
  icon?: ReactNode
  label: string
  /** Still going, which its label shimmers to show. */
  active?: boolean
  children: ReactNode
}) {
  return (
    <Collapsible>
      <CollapsibleTrigger className='group flex max-w-full min-w-0 items-center gap-1.5 rounded-md py-0.5 text-[11px] text-muted-foreground transition-colors outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/40'>
        {icon}
        <span className={active ? 'animate-pulse truncate' : 'truncate'}>{label}</span>
        <ChevronRight className='size-3 shrink-0 transition-transform group-data-[panel-open]:rotate-90' />
      </CollapsibleTrigger>
      <CollapsibleContent className='pt-1 pl-4'>{children}</CollapsibleContent>
    </Collapsible>
  )
}
