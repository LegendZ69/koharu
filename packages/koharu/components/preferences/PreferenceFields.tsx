'use client'

import { Check, Copy, RotateCcw } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { Button } from '@koharu/ui/components/button'
import { Input } from '@koharu/ui/components/input'
import {
  NumberField as NumberFieldRoot,
  NumberFieldGroup,
  NumberFieldInput,
} from '@koharu/ui/components/number-field'
import { Textarea } from '@koharu/ui/components/textarea'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'

export function PreferencePage({
  title,
  description,
  onReset,
  resetDisabled = false,
  resetLabel,
  children,
}: {
  title: string
  description: string
  onReset?: () => void
  resetDisabled?: boolean
  resetLabel?: string
  children: React.ReactNode
}) {
  const { t } = useTranslation()
  return (
    <div className='max-w-3xl'>
      <header className='mb-8 flex items-start justify-between gap-4'>
        <div className='min-w-0'>
          <h2 className='text-[20px] font-semibold tracking-[-0.02em]'>{title}</h2>
          <p className='mt-1 max-w-xl text-[12px] leading-5 text-muted-foreground'>{description}</p>
        </div>
        {onReset && (
          <Button
            type='button'
            variant='outline'
            size='sm'
            className='mt-0.5 shrink-0 gap-1.5 text-muted-foreground hover:text-foreground'
            disabled={resetDisabled}
            onClick={onReset}
          >
            <RotateCcw className='size-3.5' />
            {resetLabel ?? t('settings.resetSection')}
          </Button>
        )}
      </header>
      <div className='grid gap-8'>{children}</div>
    </div>
  )
}

export function PreferenceSection({
  title,
  description,
  children,
}: {
  title: string
  description?: string
  children: React.ReactNode
}) {
  return (
    <section>
      <div className='mb-3'>
        <h3 className='text-[12px] font-semibold'>{title}</h3>
        {description && (
          <p className='mt-0.5 text-[11px] leading-4 text-muted-foreground'>{description}</p>
        )}
      </div>
      <div className='divide-y divide-border rounded-xl border border-border/80 bg-[var(--surface-panel)] px-5'>
        {children}
      </div>
    </section>
  )
}

export function PreferenceRow({
  title,
  description,
  onReset,
  resetLabel,
  children,
  align = 'center',
  stacked = false,
}: {
  title: React.ReactNode
  description?: string
  onReset?: () => void
  resetLabel?: string
  children: React.ReactNode
  align?: 'center' | 'start'
  stacked?: boolean
}) {
  const { t } = useTranslation()
  const label =
    resetLabel ??
    (typeof title === 'string'
      ? t('settings.resetSetting', { setting: title })
      : t('settings.resetToDefault'))
  return (
    <div
      className={
        stacked
          ? 'grid gap-3 py-3.5'
          : `grid grid-cols-[minmax(150px,0.9fr)_minmax(220px,1.1fr)] gap-6 py-3.5 ${align === 'start' ? 'items-start' : 'items-center'}`
      }
    >
      <div>
        <div className='flex items-center gap-1.5'>
          <div className='text-[12px] font-medium'>{title}</div>
          {onReset && (
            <Tooltip>
              <TooltipTrigger
                render={
                  <Button
                    type='button'
                    variant='ghost'
                    size='icon-xs'
                    className='size-5 shrink-0 text-muted-foreground hover:text-foreground'
                    aria-label={label}
                    onClick={onReset}
                  />
                }
              >
                <RotateCcw className='size-3' />
              </TooltipTrigger>
              <TooltipContent side='top'>{t('settings.resetToDefault')}</TooltipContent>
            </Tooltip>
          )}
        </div>
        {description && (
          <p className='mt-0.5 text-[10px] leading-4 text-muted-foreground'>{description}</p>
        )}
      </div>
      <div className='min-w-0'>{children}</div>
    </div>
  )
}

export function TextField({
  label,
  value,
  type = 'text',
  onChange,
}: {
  label: string
  value: string
  type?: 'text' | 'url'
  onChange: (value: string) => void
}) {
  return (
    <label className='grid gap-1 text-[10px] text-muted-foreground'>
      {label}
      <Input
        type={type}
        value={value}
        className='h-8 text-[12px] text-foreground'
        onChange={(event) => onChange(event.currentTarget.value)}
      />
    </label>
  )
}

/** A number the field clamps to `min` and `max` as it's typed, or nothing. */
export function NumberField({
  label,
  value,
  min,
  max,
  step,
  integer = false,
  placeholder,
  disabled = false,
  onChange,
}: {
  label: string
  value: number | null
  min?: number
  max?: number
  step?: number
  /** Whole numbers only. */
  integer?: boolean
  placeholder?: string
  disabled?: boolean
  onChange: (value: number | null) => void
}) {
  // The label takes the room a wrapped neighbour's label adds, so inputs side by side line up. Its
  // one column is the label's width, not the input's default 20-character width.
  return (
    <label className='grid grid-cols-1 grid-rows-[1fr_auto] gap-1 text-[10px] text-muted-foreground'>
      {label}
      <NumberFieldRoot
        value={value}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        format={integer ? { maximumFractionDigits: 0, useGrouping: false } : undefined}
        onValueChange={onChange}
      >
        <NumberFieldGroup className='h-8 rounded-lg focus-within:ring-3 focus-within:ring-ring/50'>
          <NumberFieldInput
            placeholder={placeholder}
            className='px-2.5 text-left text-[12px] text-foreground placeholder:text-muted-foreground'
          />
        </NumberFieldGroup>
      </NumberFieldRoot>
    </label>
  )
}

/** Displays a built-in prompt template as read-only selectable text with a copy button. */
export function ReadOnlyPrompt({ label, value }: { label: string; value: string }) {
  const { t } = useTranslation()
  const [copied, setCopied] = useState(false)

  useEffect(() => {
    if (!copied) return
    const timer = window.setTimeout(() => setCopied(false), 1500)
    return () => window.clearTimeout(timer)
  }, [copied])

  return (
    <div className='relative'>
      <Textarea
        aria-label={label}
        readOnly
        value={value}
        className='min-h-24 resize-none border-border/60 bg-muted/35 pr-9 text-[11px] leading-5 text-muted-foreground select-text focus-visible:border-border focus-visible:ring-0 dark:bg-muted/20'
      />
      <Tooltip>
        <TooltipTrigger
          render={
            <Button
              type='button'
              variant='ghost'
              size='icon-xs'
              disabled={!value}
              aria-label={t('settings.copyPrompt', { prompt: label })}
              className='absolute top-1.5 right-1.5 size-6 text-muted-foreground hover:text-foreground'
              onClick={() =>
                void navigator.clipboard
                  ?.writeText(value)
                  .then(() => setCopied(true))
                  .catch(() => undefined)
              }
            />
          }
        >
          {copied ? <Check className='size-3' /> : <Copy className='size-3' />}
        </TooltipTrigger>
        <TooltipContent side='top'>{t(copied ? 'common.copied' : 'common.copy')}</TooltipContent>
      </Tooltip>
    </div>
  )
}
