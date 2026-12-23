'use client'

import { useMutation } from '@tanstack/react-query'
import { openUrl } from '@tauri-apps/plugin-opener'
import { Eraser, FileJson, LogIn } from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'

import {
  NumberField,
  PreferencePage,
  PreferenceRow,
  PreferenceSection,
} from '@/components/preferences/PreferenceFields'
import { modelsKey, refresh, send, useVendors, vendorsKey } from '@/lib/queries'
import { vendorName, vendorTraits, type VendorTraits } from '@/lib/vendors'
import {
  Channel,
  commands,
  type Endpoint,
  type Providers,
  type SignInPrompt,
  type Vendor,
} from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import { Input } from '@koharu/ui/components/input'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'

const GOOGLE_OAUTH_CLIENT_SECRET = 'google-oauth-client'

/** Lists the vendors and models again after a key or a sign-in changed. */
export function vendorsChanged() {
  return refresh(vendorsKey, modelsKey)
}

/** Merges `patch` into `value[vendor]`, dropping unset fields and removing empty entries. */
export function patchProviderEndpoint(
  value: Providers,
  vendor: string,
  patch: Endpoint,
): Providers {
  const endpoint: Endpoint = { ...value[vendor], ...patch }
  if (!endpoint.base_url?.trim()) delete endpoint.base_url
  if (endpoint.context_window == null) delete endpoint.context_window
  if (!endpoint.project?.trim()) delete endpoint.project
  if (!endpoint.location?.trim()) delete endpoint.location
  if (!endpoint.batch_bucket?.trim()) delete endpoint.batch_bucket
  const next = { ...value }
  if (Object.keys(endpoint).length > 0) next[vendor] = endpoint
  else delete next[vendor]
  return next
}

/** True only when `endpoint` holds an active override for a field this vendor actually exposes. */
export function hasProviderEndpointOverrides(
  endpoint: Endpoint | undefined,
  traits: VendorTraits,
): boolean {
  if (!endpoint) return false
  if (traits.server && Boolean(endpoint.base_url?.trim())) return true
  if (traits.contextWindow && endpoint.context_window != null) return true
  if (
    traits.vertex &&
    (Boolean(endpoint.project?.trim()) ||
      Boolean(endpoint.location?.trim()) ||
      Boolean(endpoint.batch_bucket?.trim()))
  ) {
    return true
  }
  return false
}

type GoogleJsonKind =
  | { kind: 'oauth-client'; project: string | null }
  | { kind: 'credential'; project: string | null }
  | { kind: 'api-key'; project: null }

/** Inspects pasted or uploaded Google credentials to distinguish Desktop OAuth client JSONs from
 * direct credentials (`service_account`, `authorized_user`, or API key) and extract project IDs. */
function inspectGoogleInput(raw: string): GoogleJsonKind {
  const trimmed = raw.trim()
  if (!trimmed.startsWith('{')) return { kind: 'api-key', project: null }
  try {
    const parsed = JSON.parse(trimmed) as Record<string, unknown>
    const clientBlock =
      (parsed.installed as Record<string, unknown> | undefined) ??
      (parsed.web as Record<string, unknown> | undefined)
    if (
      clientBlock &&
      typeof clientBlock === 'object' &&
      typeof clientBlock.client_id === 'string'
    ) {
      const project =
        typeof clientBlock.project_id === 'string' && clientBlock.project_id.trim()
          ? clientBlock.project_id.trim()
          : null
      return { kind: 'oauth-client', project }
    }
    const projectRaw =
      typeof parsed.project_id === 'string'
        ? parsed.project_id
        : typeof parsed.quota_project_id === 'string'
          ? parsed.quota_project_id
          : null
    const project = projectRaw && projectRaw.trim() ? projectRaw.trim() : null
    return { kind: 'credential', project }
  } catch {
    return { kind: 'credential', project: null }
  }
}

/** Each vendor's API key, or its sign-in for one the user signs in to with their plan, kept in
 * the OS credential store and saved apart from `config.toml`, and the `[providers]` endpoint
 * settings such as base URL, context window, or Vertex AI project and location. */
export function ProviderPreferences({
  value,
  onChange,
}: {
  value: Providers
  onChange: (value: Providers) => void
}) {
  const { t } = useTranslation()
  const vendors = useVendors()
  const update = (vendor: string, patch: Endpoint) =>
    onChange(patchProviderEndpoint(value, vendor, patch))

  const anyEndpointOverrides = (vendors.data ?? []).some((vendor) =>
    hasProviderEndpointOverrides(value[vendor.name], vendorTraits[vendor.name] ?? {}),
  )

  return (
    <PreferencePage
      title={t('settings.providers.title')}
      description={t('settings.providers.description')}
      onReset={() => onChange({})}
      resetDisabled={!anyEndpointOverrides}
    >
      <PreferenceSection
        title={t('settings.providers.connections')}
        description={t('settings.providers.connectionsDescription')}
      >
        {(vendors.data ?? []).map((vendor) => {
          const traits = vendorTraits[vendor.name] ?? {}
          const hasEndpointOverrides = hasProviderEndpointOverrides(value[vendor.name], traits)
          return (
            <PreferenceRow
              key={vendor.name}
              title={vendorName(vendor.name, t)}
              align='start'
              onReset={
                hasEndpointOverrides
                  ? () => {
                      const next = { ...value }
                      delete next[vendor.name]
                      onChange(next)
                    }
                  : undefined
              }
            >
              <div className='grid gap-2'>
                {traits.signsIn ? (
                  <SignInField vendor={vendor} />
                ) : traits.googleAuth ? (
                  <GoogleFields
                    vendor={vendor}
                    endpoint={value[vendor.name]}
                    showProjectLocation={Boolean(traits.vertex)}
                    onEndpointChange={(patch) => update(vendor.name, patch)}
                  />
                ) : (
                  <KeyField vendor={vendor} />
                )}
                {traits.server && (
                  <BaseUrlField
                    value={value[vendor.name]?.base_url ?? ''}
                    onChange={(base_url) => update(vendor.name, { base_url })}
                  />
                )}
                {/* The context window, in tokens, the server runs its models with, such as
                    llama.cpp's `--ctx-size`; nothing while the server's is unknown. */}
                {traits.contextWindow && (
                  <NumberField
                    label={t('settings.providers.contextWindow')}
                    value={value[vendor.name]?.context_window ?? null}
                    min={1}
                    max={2 ** 32 - 1}
                    step={1}
                    integer
                    onChange={(context_window) => update(vendor.name, { context_window })}
                  />
                )}
              </div>
            </PreferenceRow>
          )
        })}
      </PreferenceSection>
    </PreferencePage>
  )
}

/** A vendor's key, written to the credential store on blur/Enter in Settings or on submit in compact
 * mode. */
export function KeyField({
  vendor,
  compact = false,
  onConnected,
}: {
  vendor: Vendor
  compact?: boolean
  onConnected?: () => void
}) {
  const { t } = useTranslation()
  const inputId = useId()
  const [draft, setDraft] = useState('')
  const name = vendorName(vendor.name, t)

  const store = useMutation({
    mutationFn: async (key: string | null) => {
      await commands.setApiKey(vendor.name, key)
      // Run inside mutationFn so switching Settings tabs or closing Settings before setApiKey
      // settles still invalidates vendors and models.
      await vendorsChanged()
    },
    onSuccess: (_, key) => {
      setDraft('')
      if (key !== null) onConnected?.()
    },
  })

  const commit = () => {
    const trimmed = draft.trim()
    if (trimmed && !store.isPending) store.mutate(trimmed)
  }

  return (
    <div className='grid gap-1'>
      {!compact && (
        <label htmlFor={inputId} className='text-[10px] text-muted-foreground'>
          {t('settings.providers.credential')}
        </label>
      )}
      <div className='flex gap-1.5'>
        <Input
          id={inputId}
          aria-label={t('settings.providers.credentialLabel', { provider: name })}
          type='text'
          autoComplete='off'
          autoCapitalize='none'
          spellCheck={false}
          value={draft}
          placeholder={
            vendor.connected
              ? t('settings.providers.configured')
              : t('settings.providers.notConfigured')
          }
          className={
            compact
              ? 'h-7 min-w-0 flex-1 text-[11px] [-webkit-text-security:disc] [&::placeholder]:[-webkit-text-security:none]'
              : 'h-8 min-w-0 flex-1 text-[12px] [-webkit-text-security:disc] [&::placeholder]:[-webkit-text-security:none]'
          }
          onChange={(event) => setDraft(event.currentTarget.value)}
          onBlur={() => {
            if (!compact) commit()
          }}
          onKeyDown={(event) => {
            if (event.key !== 'Enter') return
            if (compact) {
              event.preventDefault()
              commit()
            } else {
              event.currentTarget.blur()
            }
          }}
        />
        {compact && (
          <Button
            type='button'
            size='sm'
            className='h-7 shrink-0 px-2.5 text-[11px]'
            disabled={!draft.trim() || store.isPending}
            onClick={commit}
          >
            {t('agent.connect')}
          </Button>
        )}
        {vendor.connected && (
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type='button'
                  variant='destructive'
                  size={compact ? 'icon-sm' : 'icon'}
                  className={compact ? 'size-7 shrink-0' : undefined}
                  aria-label={t('settings.providers.clearCredential', { provider: name })}
                  disabled={store.isPending}
                  onClick={() => store.mutate(null)}
                />
              }
            >
              <Eraser className={compact ? 'size-3.5' : undefined} />
            </TooltipTrigger>
            <TooltipContent>
              {t('settings.providers.clearCredential', { provider: name })}
            </TooltipContent>
          </Tooltip>
        )}
      </div>
    </div>
  )
}

/** Google AI / Vertex AI credential controls: accepts an API key, service account JSON, Google
 * Cloud ADC (`authorized_user`) JSON, or Desktop OAuth client JSON (which automatically starts
 * browser Google sign-in), plus a direct Sign in with Google button and optional Vertex project ID
 * and location fields. */
export function GoogleFields({
  vendor,
  endpoint,
  showProjectLocation = false,
  onEndpointChange,
  compact = false,
  onConnected,
}: {
  vendor: Vendor
  endpoint?: Endpoint
  showProjectLocation?: boolean
  onEndpointChange: (patch: Endpoint) => void
  compact?: boolean
  onConnected?: () => void
}) {
  const { t } = useTranslation()
  const inputId = useId()
  const fileRef = useRef<HTMLInputElement>(null)
  const cancelled = useRef(false)
  const [draft, setDraft] = useState('')
  const [prompt, setPrompt] = useState<SignInPrompt | null>(null)
  const name = vendorName(vendor.name, t)

  const signIn = useMutation({
    mutationFn: async () => {
      cancelled.current = false
      const channel = new Channel<SignInPrompt>()
      channel.onmessage = (asked) => {
        setPrompt(asked)
        if (!asked.opened) void openUrl(asked.url).catch(() => undefined)
      }
      await commands.signIn(vendor.name, channel)
      await vendorsChanged()
      return !cancelled.current
    },
    onSuccess: (completed) => {
      if (completed) onConnected?.()
    },
    onSettled: () => setPrompt(null),
  })

  const clear = useMutation({
    mutationFn: async () => {
      await commands.signOut(vendor.name)
      await vendorsChanged()
    },
  })

  const store = useMutation({
    mutationFn: async (raw: string) => {
      const inspected = inspectGoogleInput(raw)
      if (inspected.kind === 'oauth-client') {
        await commands.setApiKey(GOOGLE_OAUTH_CLIENT_SECRET, raw)
      } else {
        await commands.setApiKey(vendor.name, raw)
        await vendorsChanged()
      }
      return inspected
    },
    onSuccess: (inspected) => {
      setDraft('')
      if (inspected.project && showProjectLocation && !endpoint?.project) {
        onEndpointChange({ project: inspected.project })
      }
      if (inspected.kind === 'oauth-client') {
        signIn.mutate()
        return
      }
      onConnected?.()
    },
  })

  const busy = store.isPending || signIn.isPending || clear.isPending

  const commit = () => {
    const trimmed = draft.trim()
    if (trimmed && !busy) store.mutate(trimmed)
  }

  return (
    <div className='grid gap-2'>
      <div className='grid gap-1'>
        {!compact && (
          <label htmlFor={inputId} className='text-[10px] text-muted-foreground'>
            {t('settings.providers.credential')}
          </label>
        )}
        <div className='flex gap-1.5'>
          <Input
            id={inputId}
            aria-label={t('settings.providers.credentialLabel', { provider: name })}
            type='text'
            autoComplete='off'
            autoCapitalize='none'
            spellCheck={false}
            value={draft}
            placeholder={
              vendor.connected
                ? t('settings.providers.configured')
                : showProjectLocation
                  ? t('settings.providers.vertexCredentialPlaceholder')
                  : t('settings.providers.googleCredentialPlaceholder')
            }
            className={
              compact
                ? 'h-7 min-w-0 flex-1 text-[11px] [-webkit-text-security:disc] [&::placeholder]:[-webkit-text-security:none]'
                : 'h-8 min-w-0 flex-1 text-[12px] [-webkit-text-security:disc] [&::placeholder]:[-webkit-text-security:none]'
            }
            onChange={(event) => setDraft(event.currentTarget.value)}
            onBlur={() => {
              if (!compact) commit()
            }}
            onKeyDown={(event) => {
              if (event.key !== 'Enter') return
              if (compact) {
                event.preventDefault()
                commit()
              } else {
                event.currentTarget.blur()
              }
            }}
          />
          <input
            ref={fileRef}
            type='file'
            accept='.json,application/json'
            className='hidden'
            onChange={(event) => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (!file) return
              void file.text().then((text) => {
                const trimmed = text.trim()
                if (trimmed) store.mutate(trimmed)
              })
            }}
          />
          <Tooltip>
            <TooltipTrigger
              render={
                <Button
                  type='button'
                  variant='outline'
                  size={compact ? 'icon-sm' : 'icon'}
                  className={compact ? 'size-7 shrink-0' : 'shrink-0'}
                  aria-label={t('settings.providers.loadGoogleJson')}
                  disabled={busy}
                  onClick={() => fileRef.current?.click()}
                />
              }
            >
              <FileJson className={compact ? 'size-3.5' : 'size-4'} />
            </TooltipTrigger>
            <TooltipContent>{t('settings.providers.loadGoogleJson')}</TooltipContent>
          </Tooltip>
          {compact && (
            <Button
              type='button'
              size='sm'
              className='h-7 shrink-0 px-2.5 text-[11px]'
              disabled={!draft.trim() || busy}
              onClick={commit}
            >
              {t('agent.connect')}
            </Button>
          )}
          {vendor.connected && (
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    type='button'
                    variant='destructive'
                    size={compact ? 'icon-sm' : 'icon'}
                    className={compact ? 'size-7 shrink-0' : 'shrink-0'}
                    aria-label={t('settings.providers.clearCredential', { provider: name })}
                    disabled={busy}
                    onClick={() => clear.mutate()}
                  />
                }
              >
                <Eraser className={compact ? 'size-3.5' : undefined} />
              </TooltipTrigger>
              <TooltipContent>
                {t('settings.providers.clearCredential', { provider: name })}
              </TooltipContent>
            </Tooltip>
          )}
        </div>
      </div>

      {signIn.isPending ? (
        <div className='grid gap-2 rounded-md border bg-muted/40 p-2.5'>
          <p className='text-[11px] leading-4 text-muted-foreground'>
            {prompt === null
              ? t('settings.providers.signingIn')
              : t('settings.providers.browserHint')}
          </p>
          <div className='flex flex-wrap gap-2'>
            {prompt && (
              <Button
                type='button'
                variant='outline'
                size='sm'
                onClick={() => void openUrl(prompt.url).catch(() => undefined)}
              >
                {t('settings.providers.openPage')}
              </Button>
            )}
            <Button
              type='button'
              variant='ghost'
              size='sm'
              onClick={() => {
                cancelled.current = true
                send(commands.stopSignIn)
              }}
            >
              {t('common.cancel')}
            </Button>
          </div>
        </div>
      ) : (
        <div className='flex flex-wrap items-center gap-1.5'>
          <Button
            type='button'
            variant='outline'
            size='sm'
            className={compact ? 'h-7 gap-1.5 text-[11px]' : 'gap-1.5'}
            aria-label={t('settings.providers.signInLabel', { provider: name })}
            disabled={busy}
            onClick={() => signIn.mutate()}
          >
            <LogIn className='size-3.5' />
            {t('settings.providers.signInWithGoogle')}
          </Button>
          {vendor.connected && (
            <Button
              type='button'
              variant='destructive'
              size='sm'
              className={compact ? 'h-7 text-[11px]' : undefined}
              aria-label={t('settings.providers.signOutLabel', { provider: name })}
              disabled={busy}
              onClick={() => clear.mutate()}
            >
              {t('settings.providers.signOut')}
            </Button>
          )}
        </div>
      )}

      {showProjectLocation && (
        <div className='grid gap-2'>
          <div className='grid grid-cols-2 gap-2'>
            <CommitTextField
              label={t('settings.providers.projectId')}
              value={endpoint?.project ?? ''}
              placeholder={t('settings.providers.optional')}
              compact={compact}
              onChange={(project) => onEndpointChange({ project: project || undefined })}
            />
            <CommitTextField
              label={t('settings.providers.location')}
              value={endpoint?.location ?? ''}
              placeholder='global'
              compact={compact}
              onChange={(location) => onEndpointChange({ location: location || undefined })}
            />
          </div>
          <CommitTextField
            label={t('settings.providers.batchBucket')}
            value={endpoint?.batch_bucket ?? ''}
            placeholder={t('settings.providers.batchBucketPlaceholder')}
            compact={compact}
            onChange={(batch_bucket) =>
              onEndpointChange({ batch_bucket: batch_bucket || undefined })
            }
          />
        </div>
      )}

      <p className='text-[10px] leading-4 text-muted-foreground'>
        {showProjectLocation
          ? t('settings.providers.vertexHint')
          : t('settings.providers.googleHint')}
      </p>
    </div>
  )
}

/** A vendor's sign-in with the user's plan: a button that signs in, showing the page and the code
 * the sign-in waits on, or signs out. The browser opens on the page unless the sign-in opened it. */
export function SignInField({
  vendor,
  compact = false,
  onConnected,
}: {
  vendor: Vendor
  compact?: boolean
  onConnected?: () => void
}) {
  const { t } = useTranslation()
  const cancelled = useRef(false)
  const [prompt, setPrompt] = useState<SignInPrompt | null>(null)
  const name = vendorName(vendor.name, t)
  const signIn = useMutation({
    mutationFn: async () => {
      cancelled.current = false
      const channel = new Channel<SignInPrompt>()
      channel.onmessage = (asked) => {
        setPrompt(asked)
        if (!asked.opened) void openUrl(asked.url).catch(() => undefined)
      }
      await commands.signIn(vendor.name, channel)
      await vendorsChanged()
      return !cancelled.current
    },
    onSuccess: (completed) => {
      if (completed) onConnected?.()
    },
    onSettled: () => setPrompt(null),
  })
  const signOut = useMutation({
    mutationFn: async () => {
      await commands.signOut(vendor.name)
      await vendorsChanged()
    },
  })

  return (
    <div className='grid gap-1'>
      {!compact && (
        <span className='text-[10px] text-muted-foreground'>
          {t('settings.providers.subscription')}
        </span>
      )}
      {signIn.isPending ? (
        <div className='grid gap-2 rounded-md border bg-muted/40 p-2.5'>
          {prompt?.code && (
            <p className='font-mono text-base font-semibold tracking-[0.18em] select-text'>
              {prompt.code}
            </p>
          )}
          <p className='text-[11px] leading-4 text-muted-foreground'>
            {prompt === null
              ? t('settings.providers.signingIn')
              : prompt.code
                ? t('settings.providers.deviceCodeHint')
                : t('settings.providers.browserHint')}
          </p>
          <div className='flex flex-wrap gap-2'>
            {prompt && (
              <Button
                type='button'
                variant='outline'
                size='sm'
                onClick={() => void openUrl(prompt.url).catch(() => undefined)}
              >
                {t('settings.providers.openPage')}
              </Button>
            )}
            <Button
              type='button'
              variant='ghost'
              size='sm'
              onClick={() => {
                cancelled.current = true
                send(commands.stopSignIn)
              }}
            >
              {t('common.cancel')}
            </Button>
          </div>
        </div>
      ) : (
        <Button
          type='button'
          variant={vendor.connected ? 'destructive' : 'outline'}
          size='sm'
          className={compact ? 'h-7 justify-self-start text-[11px]' : 'justify-self-start'}
          aria-label={
            vendor.connected
              ? t('settings.providers.signOutLabel', { provider: name })
              : t('settings.providers.signInLabel', { provider: name })
          }
          onClick={() => (vendor.connected ? signOut.mutate() : signIn.mutate())}
        >
          {vendor.connected ? t('settings.providers.signOut') : t('settings.providers.signIn')}
        </Button>
      )}
    </div>
  )
}

/** A text field that commits its trimmed value on blur or Enter, keeping its draft in sync with
 * external updates. */
function CommitTextField({
  label,
  value,
  placeholder,
  compact = false,
  onChange,
}: {
  label: string
  value: string
  placeholder?: string
  compact?: boolean
  onChange: (value: string) => void
}) {
  const [draft, setDraft] = useState(value)

  useEffect(() => {
    setDraft(value)
  }, [value])

  const commit = () => {
    const trimmed = draft.trim()
    if (trimmed !== value) onChange(trimmed)
  }

  return (
    <label className='grid gap-1 text-[10px] text-muted-foreground'>
      {label}
      <Input
        type='text'
        autoComplete='off'
        autoCapitalize='none'
        spellCheck={false}
        value={draft}
        placeholder={placeholder}
        className={compact ? 'h-7 text-[11px] text-foreground' : 'h-8 text-[12px] text-foreground'}
        onChange={(event) => setDraft(event.currentTarget.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === 'Enter') event.currentTarget.blur()
        }}
      />
    </label>
  )
}

/** A base URL, which reaches the preferences when the field loses the focus holding a URL, or
 * nothing for the vendor's own server, and shows what they then hold. */
function BaseUrlField({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  const { t } = useTranslation()
  const [draft, setDraft] = useState(value)

  useEffect(() => {
    setDraft(value)
  }, [value])

  const valid = draft === '' || URL.canParse(draft)
  return (
    <label className='grid gap-1 text-[10px] text-muted-foreground'>
      {t('model.baseUrl')}
      <Input
        type='url'
        value={draft}
        aria-invalid={!valid}
        className='h-8 text-[12px] text-foreground'
        onChange={(event) => setDraft(event.currentTarget.value)}
        onBlur={() => valid && draft !== value && onChange(draft)}
      />
    </label>
  )
}
