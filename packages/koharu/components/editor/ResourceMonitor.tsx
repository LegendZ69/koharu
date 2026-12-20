'use client'

import { Box, Cpu, Gauge, HardDrive, MemoryStick, Trash2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'

import { send } from '@/lib/queries'
import { receiveResources, useKoharuStore } from '@/lib/store'
import { commands } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  Popover,
  PopoverContent,
  PopoverHeader,
  PopoverTitle,
  PopoverTrigger,
} from '@koharu/ui/components/popover'
import { Tooltip, TooltipContent, TooltipTrigger } from '@koharu/ui/components/tooltip'

export function ResourceMonitor() {
  const { t } = useTranslation()
  const resources = useKoharuStore((state) => state.resources)
  const [open, setOpen] = useState(false)
  const [tooltipOpen, setTooltipOpen] = useState(false)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const contentRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const close = () => setOpen(false)
    const onOutsidePointerDown = (event: PointerEvent) => {
      const target = event.target
      if (!(target instanceof Node)) {
        setOpen(false)
        return
      }
      if (triggerRef.current?.contains(target) || contentRef.current?.contains(target)) {
        return
      }
      setOpen(false)
    }
    document.addEventListener('pointerdown', onOutsidePointerDown, true)
    window.addEventListener('blur', close)
    // Refresh live telemetry promptly while the popover is open without
    // forcing rapid background polling while closed.
    const poll = () => {
      void commands
        .getSystemResources()
        .then(receiveResources)
        .catch(() => undefined)
    }
    poll()
    const timer = setInterval(poll, 2000)
    return () => {
      clearInterval(timer)
      document.removeEventListener('pointerdown', onOutsidePointerDown, true)
      window.removeEventListener('blur', close)
    }
  }, [open])

  if (!resources) return null

  const device =
    resources.devices.find((candidate) => candidate.selected) ?? resources.devices[0] ?? null
  const cpu = percent(resources.process_cpu_percent)
  const sysCpu = percent(resources.system_cpu_percent)
  const ramRatio =
    resources.system_memory_total_bytes > 0
      ? Math.min(100, (resources.process_memory_bytes / resources.system_memory_total_bytes) * 100)
      : 0
  const ram = percent(ramRatio)
  const ramApp = formatBytes(resources.process_memory_bytes)
  const ramSysUsed = formatBytes(resources.system_memory_used_bytes)
  const ramTotal = formatBytes(resources.system_memory_total_bytes)
  const vramRatio =
    device?.memory_used_bytes != null &&
    device.memory_budget_bytes != null &&
    device.memory_budget_bytes > 0
      ? Math.min(100, (device.memory_used_bytes / device.memory_budget_bytes) * 100)
      : null

  return (
    <div className='ml-auto min-w-0 shrink-0'>
      <Popover
        open={open}
        onOpenChange={(next) => {
          setOpen(next)
          if (next) setTooltipOpen(false)
        }}
      >
        <Tooltip open={!open && tooltipOpen} onOpenChange={(next) => setTooltipOpen(!open && next)}>
          <PopoverTrigger
            render={
              <TooltipTrigger
                render={
                  <button
                    ref={triggerRef}
                    type='button'
                    aria-label={t('resources.summary', { ram, cpu })}
                    className='flex items-center gap-1 text-[10px] text-muted-foreground tabular-nums outline-none focus-visible:ring-2 focus-visible:ring-ring/25'
                  />
                }
              >
                <span className='flex h-6 min-w-10 items-center justify-between gap-0.5 rounded-md bg-primary/[0.07] px-1 hover:bg-primary/[0.12] hover:text-foreground'>
                  <MemoryStick className='size-3 shrink-0' />
                  {ram}
                </span>
                <span className='flex h-6 min-w-10 items-center justify-between gap-0.5 rounded-md bg-primary/[0.07] px-1 hover:bg-primary/[0.12] hover:text-foreground'>
                  <Cpu className='size-3 shrink-0' />
                  {cpu}
                </span>
              </TooltipTrigger>
            }
          />
          <TooltipContent side='top'>
            {t('resources.tooltip', { ramUsed: ramApp, ramTotal, cpu })}
          </TooltipContent>
        </Tooltip>
        <PopoverContent
          ref={contentRef}
          align='start'
          side='top'
          sideOffset={6}
          className='w-96 max-w-[calc(100vw-1rem)] gap-0 overflow-hidden rounded-xl border border-border/60 bg-[var(--surface-floating)] p-0 shadow-[var(--shadow-panel)]'
        >
          <PopoverHeader className='flex flex-row items-center justify-between border-b border-border/50 px-3 py-2'>
            <PopoverTitle className='flex items-center gap-2 text-[11px]'>
              <Gauge className='size-3.5 text-primary' />
              {t('resources.title')}
            </PopoverTitle>
            <span className='text-[9px] text-muted-foreground tabular-nums'>
              {t('resources.cores', { count: resources.cpu_cores })}
            </span>
          </PopoverHeader>

          <div className='divide-y divide-border/50 px-1.5 py-1 text-[11px]'>
            <ResourceRow
              icon={Cpu}
              label={t('resources.cpu')}
              value={cpu}
              percent={resources.process_cpu_percent}
              detail={
                resources.helper_process_count > 0
                  ? t('resources.cpuDetailHelpers', {
                      system: sysCpu,
                      helpers: resources.helper_process_count,
                    })
                  : t('resources.cpuDetail', { system: sysCpu })
              }
            />
            <ResourceRow
              icon={MemoryStick}
              label={t('resources.ram')}
              value={ram}
              percent={ramRatio}
              detail={t('resources.ramDetail', {
                app: ramApp,
                systemUsed: ramSysUsed,
                total: ramTotal,
              })}
            />
            {resources.devices.map((dev, index) => {
              const util = dev.utilization_percent == null ? null : percent(dev.utilization_percent)
              const used = dev.memory_used_bytes
              const budget = dev.memory_budget_bytes
              const vramPct =
                used != null && budget != null && budget > 0
                  ? Math.min(100, (used / budget) * 100)
                  : null
              const vramStr = used != null && budget != null ? formatMemoryPair(used, budget) : null
              const appGpuStr =
                dev.process_memory_used_bytes != null && dev.process_memory_used_bytes > 0
                  ? formatBytes(dev.process_memory_used_bytes)
                  : null
              const subUtil =
                dev.renderer_utilization_percent != null && dev.tiler_utilization_percent != null
                  ? t('resources.gpuSubUtil', {
                      renderer: percent(dev.renderer_utilization_percent),
                      tiler: percent(dev.tiler_utilization_percent),
                    })
                  : null
              const detailParts = [
                vramStr
                  ? t('resources.vramValue', { value: vramStr })
                  : t('resources.vramUnavailable'),
                appGpuStr ? t('resources.appVram', { value: appGpuStr }) : null,
                subUtil,
              ].filter(Boolean)
              return (
                <ResourceRow
                  key={`${dev.name}-${index}`}
                  icon={HardDrive}
                  label={`${dev.name} (${dev.backend})`}
                  value={util ?? (vramPct != null ? percent(vramPct) : '—')}
                  percent={dev.utilization_percent ?? vramPct ?? vramRatio ?? 0}
                  detail={detailParts.join(' · ')}
                />
              )
            })}
          </div>

          <div className='border-t border-border/50 px-3 py-2'>
            <div className='flex items-center justify-between gap-2'>
              <span className='flex items-center gap-1.5 text-[10px] font-medium text-muted-foreground'>
                <Box className='size-3 text-primary/80' />
                {t('resources.loadedModels', { count: resources.loaded_models.length })}
              </span>
              {resources.loaded_models.length > 0 && (
                <Button
                  type='button'
                  variant='ghost'
                  size='xs'
                  className='h-5 gap-1 px-1.5 text-[10px] text-muted-foreground hover:text-destructive'
                  onClick={() => send(commands.unload)}
                >
                  <Trash2 className='size-2.5' />
                  {t('menu.unloadModels')}
                </Button>
              )}
            </div>
            {resources.loaded_models.length === 0 ? (
              <p className='mt-1 text-[10px] text-muted-foreground/80'>
                {t('resources.noModelsLoaded')}
              </p>
            ) : (
              <ul className='mt-1.5 space-y-1'>
                {resources.loaded_models.map((model) => (
                  <li
                    key={`${model.stage}:${model.name}`}
                    className='flex items-center justify-between gap-2 text-[10px]'
                  >
                    <span className='truncate font-medium text-foreground'>{model.name}</span>
                    <span className='shrink-0 rounded bg-muted px-1.5 py-0.5 text-[9px] text-muted-foreground'>
                      {t(`phase.${model.stage}`, { defaultValue: model.stage })}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </PopoverContent>
      </Popover>
    </div>
  )
}

function ResourceRow({
  icon: Icon,
  label,
  value,
  detail,
  percent: fillPercent,
}: {
  icon: typeof Cpu
  label: string
  value: string
  detail: string
  percent: number
}) {
  const clamped = Math.max(0, Math.min(100, fillPercent || 0))
  return (
    <div className='px-2 py-2'>
      <div className='grid grid-cols-[16px_minmax(0,1fr)_auto] items-center gap-x-2.5'>
        <Icon className='size-3.5 shrink-0 text-muted-foreground' />
        <div className='min-w-0'>
          <span className='block truncate text-foreground'>{label}</span>
          <span
            className='block text-[9px] leading-3.5 break-words text-muted-foreground'
            title={detail}
          >
            {detail}
          </span>
        </div>
        <span className='text-right font-medium text-foreground tabular-nums'>{value}</span>
      </div>
      <div className='mt-1.5 h-1 w-full overflow-hidden rounded-full bg-foreground/10'>
        <div
          className='h-full rounded-full bg-primary/75 transition-[width] duration-300'
          style={{ width: `${clamped}%` }}
        />
      </div>
    </div>
  )
}

export function formatMemoryPair(used: number, total: number): string {
  const unit = total >= 1024 ** 3 ? 1024 ** 3 : 1024 ** 2
  return `${(used / unit).toFixed(1)}/${(total / unit).toFixed(1)} ${unit === 1024 ** 3 ? 'GB' : 'MB'}`
}

function percent(value: number): string {
  return `${Math.min(Math.max(0, value), 100).toFixed(0)}%`
}

export function formatBytes(value: number): string {
  if (value >= 1024 ** 3) return `${(value / 1024 ** 3).toFixed(1)} GB`
  if (value >= 1024 ** 2) return `${(value / 1024 ** 2).toFixed(1)} MB`
  return `${Math.round(value / 1024)} KB`
}
