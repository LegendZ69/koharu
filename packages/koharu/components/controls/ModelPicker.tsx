'use client'

import { useVirtualizer } from '@tanstack/react-virtual'
import {
  Brain,
  Check,
  Eye,
  ListFilter,
  LoaderCircle,
  RotateCcw,
  Search,
  Wrench,
  X,
} from 'lucide-react'
import { useImperativeHandle, useMemo, useRef, useState, type Ref } from 'react'
import { useTranslation } from 'react-i18next'

import { MenuPanel } from '@/components/controls/MenuPanel'
import { vendorName } from '@/lib/vendors'
import type { Model } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  Combobox,
  ComboboxEmpty,
  ComboboxInput,
  ComboboxItem,
  ComboboxList,
  useComboboxFilteredItems,
} from '@koharu/ui/components/combobox'
import { Popover, PopoverContent, PopoverTrigger } from '@koharu/ui/components/popover'
import { ScrollArea } from '@koharu/ui/components/scroll-area'
import { cn } from '@koharu/ui/lib/utils'

type ModelSort = 'provider' | 'name-asc' | 'name-desc' | 'context-desc' | 'local-first'
type HostingFilter = 'all' | 'local' | 'cloud'

/** A row of the list: an optional vendor heading when sorted by provider, or a model item. */
type Row = { vendor: string } | { model: Model; index: number }

const LIST_HEIGHT = 288

const rowHeight = (row: Row | undefined) => (row && 'model' in row ? 44 : 24)

function formatContextShort(tokens: number | null | undefined): string | null {
  if (!tokens || tokens <= 0) return null
  if (tokens >= 1_000_000) {
    const m = tokens / 1_000_000
    return `${Number.isInteger(m) ? m : m.toFixed(1)}M`
  }
  if (tokens >= 1_000) return `${Math.round(tokens / 1_000)}K`
  return String(tokens)
}

/** Picks a model by its `vendor/model` reference with provider subtitles, capability tags,
 * search, and a filter & sort popover. */
export function ModelPicker({
  value,
  models,
  loading = false,
  disabled = false,
  onBack,
  onSelect,
}: {
  value: string | null
  models: Model[]
  loading?: boolean
  disabled?: boolean
  onBack?: () => void
  onSelect: (reference: string) => void
}) {
  const { t } = useTranslation()
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState<ModelSort>('provider')
  const [vendorFilter, setVendorFilter] = useState<string>('all')
  const [hosting, setHosting] = useState<HostingFilter>('all')
  const [onlyVision, setOnlyVision] = useState(false)
  const [onlyReasoning, setOnlyReasoning] = useState(false)
  const [onlyTools, setOnlyTools] = useState(false)
  const [onlyTranslation, setOnlyTranslation] = useState(false)
  const list = useRef<{ reveal: (index: number) => void }>(null)

  const vendors = useMemo(() => [...new Set(models.map((model) => model.vendor))], [models])

  const activeFilters =
    (sort !== 'provider' ? 1 : 0) +
    (vendorFilter !== 'all' ? 1 : 0) +
    (hosting !== 'all' ? 1 : 0) +
    (onlyVision ? 1 : 0) +
    (onlyReasoning ? 1 : 0) +
    (onlyTools ? 1 : 0) +
    (onlyTranslation ? 1 : 0)

  const resetFilters = () => {
    setSort('provider')
    setVendorFilter('all')
    setHosting('all')
    setOnlyVision(false)
    setOnlyReasoning(false)
    setOnlyTools(false)
    setOnlyTranslation(false)
  }

  const ordered = useMemo(() => {
    const filtered = models.filter((model) => {
      if (vendorFilter !== 'all' && model.vendor !== vendorFilter) return false
      if (hosting === 'local' && !model.local) return false
      if (hosting === 'cloud' && model.local) return false
      if (onlyVision && !model.images) return false
      if (onlyReasoning && !model.reasoning) return false
      if (onlyTools && !model.tools) return false
      if (onlyTranslation && model.kind !== 'translation') return false
      return true
    })

    if (sort === 'provider') {
      const groupedVendors = [...new Set(filtered.map((model) => model.vendor))]
      return groupedVendors.flatMap((vendor) => filtered.filter((model) => model.vendor === vendor))
    }

    const sorted = [...filtered]
    sorted.sort((a, b) => {
      switch (sort) {
        case 'name-asc':
          return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' })
        case 'name-desc':
          return b.name.localeCompare(a.name, undefined, { numeric: true, sensitivity: 'base' })
        case 'context-desc': {
          const diff = (b.context_window ?? 0) - (a.context_window ?? 0)
          return diff !== 0 ? diff : a.name.localeCompare(b.name)
        }
        case 'local-first': {
          if (a.local !== b.local) return a.local ? -1 : 1
          return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' })
        }
      }
    })
    return sorted
  }, [models, vendorFilter, hosting, onlyVision, onlyReasoning, onlyTools, onlyTranslation, sort])

  const filterKey = `${query}|${sort}|${vendorFilter}|${hosting}|${onlyVision}|${onlyReasoning}|${onlyTools}|${onlyTranslation}`

  const body = (
    <Combobox<Model>
      inline
      open
      virtualized
      items={ordered}
      value={ordered.find((model) => model.reference === value) ?? null}
      inputValue={query}
      readOnly={disabled}
      itemToStringLabel={(model) => model.name}
      isItemEqualToValue={(model, other) => model.reference === other.reference}
      filter={(model, text) => {
        const needle = text.trim().toLocaleLowerCase()
        if (!needle) return true
        return [model.name, model.reference, model.vendor, vendorName(model.vendor, t)].some(
          (candidate) => candidate.toLocaleLowerCase().includes(needle),
        )
      }}
      onInputValueChange={setQuery}
      onValueChange={(model) => model && onSelect(model.reference)}
      onItemHighlighted={(_, { reason, index }) => {
        if (reason === 'keyboard') list.current?.reveal(index)
      }}
    >
      <div className='mb-0.5 flex items-center gap-1 border-b border-border/60 pb-1'>
        <div className='relative flex min-w-0 flex-1 items-center rounded-md bg-muted/50 focus-within:bg-background'>
          <Search className='pointer-events-none ml-2 size-3 shrink-0 text-muted-foreground' />
          <ComboboxInput
            autoFocus
            showTrigger={false}
            aria-label={t('modelPicker.search')}
            placeholder={t('modelPicker.search')}
            className='h-7 flex-1 border-0 bg-transparent text-[11px] shadow-none focus-within:border-transparent focus-within:ring-0 [&>input]:h-7 [&>input]:px-1.5 [&>input]:text-[11px]'
          />
          {query && (
            <Button
              type='button'
              variant='ghost'
              size='icon-xs'
              aria-label={t('common.clearSearch')}
              className='mr-0.5 size-5 shrink-0 text-muted-foreground hover:text-foreground'
              onClick={() => setQuery('')}
            >
              <X className='size-3' />
            </Button>
          )}
        </div>

        <Popover>
          <PopoverTrigger
            render={
              <Button
                type='button'
                variant='ghost'
                size='icon-xs'
                aria-label={t('modelPicker.filterAndSort')}
                className={cn(
                  'relative size-7 shrink-0 rounded-md text-muted-foreground hover:bg-primary/10 hover:text-foreground',
                  activeFilters > 0 && 'bg-primary/10 text-primary',
                )}
              />
            }
          >
            <ListFilter className='size-3.5' />
            {activeFilters > 0 && (
              <span className='absolute top-1 right-1 size-1.5 rounded-full bg-primary' />
            )}
          </PopoverTrigger>
          <PopoverContent align='end' sideOffset={6} className='w-64 space-y-3 p-2.5 text-[11px]'>
            <div className='flex items-center justify-between'>
              <span className='font-medium text-foreground'>{t('modelPicker.filterAndSort')}</span>
              {activeFilters > 0 && (
                <Button
                  type='button'
                  variant='ghost'
                  size='xs'
                  className='h-5 gap-1 px-1.5 text-[10px] text-muted-foreground'
                  onClick={resetFilters}
                >
                  <RotateCcw className='size-2.5' />
                  {t('common.reset')}
                </Button>
              )}
            </div>

            <div className='space-y-1'>
              <p className='text-[10px] font-medium text-muted-foreground'>
                {t('modelPicker.sortBy')}
              </p>
              <div className='grid grid-cols-2 gap-1'>
                {(
                  [
                    ['provider', t('modelPicker.sort.provider')],
                    ['name-asc', t('modelPicker.sort.nameAsc')],
                    ['name-desc', t('modelPicker.sort.nameDesc')],
                    ['context-desc', t('modelPicker.sort.context')],
                    ['local-first', t('modelPicker.sort.localFirst')],
                  ] as const
                ).map(([option, label]) => (
                  <button
                    key={option}
                    type='button'
                    onClick={() => setSort(option)}
                    className={cn(
                      'flex items-center justify-between rounded-md px-2 py-1 text-left text-[10px] transition-colors',
                      sort === option
                        ? 'bg-primary/15 font-medium text-primary'
                        : 'bg-muted/40 text-muted-foreground hover:bg-muted hover:text-foreground',
                    )}
                  >
                    <span className='truncate'>{label}</span>
                    {sort === option && <Check className='size-3 shrink-0' />}
                  </button>
                ))}
              </div>
            </div>

            <div className='space-y-1'>
              <p className='text-[10px] font-medium text-muted-foreground'>
                {t('modelPicker.hosting')}
              </p>
              <div className='grid grid-cols-3 gap-1'>
                {(
                  [
                    ['all', t('modelPicker.hostingOptions.all')],
                    ['local', t('modelPicker.hostingOptions.local')],
                    ['cloud', t('modelPicker.hostingOptions.cloud')],
                  ] as const
                ).map(([option, label]) => (
                  <button
                    key={option}
                    type='button'
                    onClick={() => setHosting(option)}
                    className={cn(
                      'rounded-md px-2 py-1 text-center text-[10px] transition-colors',
                      hosting === option
                        ? 'bg-primary/15 font-medium text-primary'
                        : 'bg-muted/40 text-muted-foreground hover:bg-muted hover:text-foreground',
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className='space-y-1'>
              <p className='text-[10px] font-medium text-muted-foreground'>
                {t('modelPicker.capabilities')}
              </p>
              <div className='flex flex-wrap gap-1'>
                {(
                  [
                    [onlyVision, setOnlyVision, t('modelPicker.caps.vision')],
                    [onlyReasoning, setOnlyReasoning, t('modelPicker.caps.reasoning')],
                    [onlyTools, setOnlyTools, t('modelPicker.caps.tools')],
                    [onlyTranslation, setOnlyTranslation, t('modelPicker.caps.translation')],
                  ] as const
                ).map(([active, toggle, label]) => (
                  <button
                    key={label}
                    type='button'
                    onClick={() => toggle(!active)}
                    className={cn(
                      'rounded-md px-2 py-0.5 text-[10px] transition-colors',
                      active
                        ? 'bg-primary/15 font-medium text-primary'
                        : 'bg-muted/40 text-muted-foreground hover:bg-muted hover:text-foreground',
                    )}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {vendors.length > 1 && (
              <div className='space-y-1'>
                <p className='text-[10px] font-medium text-muted-foreground'>
                  {t('modelPicker.provider')}
                </p>
                <div className='flex max-h-28 flex-wrap gap-1 overflow-y-auto'>
                  <button
                    type='button'
                    onClick={() => setVendorFilter('all')}
                    className={cn(
                      'rounded-md px-2 py-0.5 text-[10px] transition-colors',
                      vendorFilter === 'all'
                        ? 'bg-primary/15 font-medium text-primary'
                        : 'bg-muted/40 text-muted-foreground hover:bg-muted hover:text-foreground',
                    )}
                  >
                    {t('modelPicker.allProviders')}
                  </button>
                  {vendors.map((vendor) => (
                    <button
                      key={vendor}
                      type='button'
                      onClick={() => setVendorFilter(vendor)}
                      className={cn(
                        'rounded-md px-2 py-0.5 text-[10px] transition-colors',
                        vendorFilter === vendor
                          ? 'bg-primary/15 font-medium text-primary'
                          : 'bg-muted/40 text-muted-foreground hover:bg-muted hover:text-foreground',
                      )}
                    >
                      {vendorName(vendor, t)}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </PopoverContent>
        </Popover>
      </div>

      {/* Its children come only while nothing matches, so it's empty, and hidden, otherwise. */}
      <ComboboxEmpty className='flex items-center gap-2 px-2.5 py-5 empty:hidden'>
        {loading && <LoaderCircle className='size-3.5 animate-spin' />}
        {t(
          loading
            ? 'modelPicker.loading'
            : models.length > 0
              ? 'modelPicker.noResults'
              : 'modelPicker.empty',
        )}
      </ComboboxEmpty>
      <ComboboxList aria-label={t('modelPicker.title')} className='max-h-none overflow-visible p-0'>
        <ModelList key={filterKey} selected={value} grouped={sort === 'provider'} ref={list} />
      </ComboboxList>
    </Combobox>
  )
  return onBack ? (
    <MenuPanel title={t('modelPicker.title')} backDisabled={disabled} onBack={onBack}>
      {body}
    </MenuPanel>
  ) : (
    <div className='min-w-0 overflow-hidden'>{body}</div>
  )
}

function ModelList({
  selected,
  grouped,
  ref,
}: {
  selected: string | null
  grouped: boolean
  ref: Ref<{ reveal: (index: number) => void }>
}) {
  const { t } = useTranslation()
  const matches = useComboboxFilteredItems<Model>()
  const rows = useMemo(
    () =>
      grouped
        ? matches.flatMap((model, index): Row[] =>
            matches[index - 1]?.vendor === model.vendor
              ? [{ model, index }]
              : [{ vendor: model.vendor }, { model, index }],
          )
        : matches.map((model, index): Row => ({ model, index })),
    [matches, grouped],
  )
  const current = rows.findIndex((row) => 'model' in row && row.model.reference === selected)
  const viewport = useRef<HTMLDivElement>(null)
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => viewport.current,
    getItemKey: (index) => {
      const row = rows[index]
      return row ? ('model' in row ? row.model.reference : `vendor:${row.vendor}`) : index
    },
    estimateSize: (index) => rowHeight(rows[index]),
    paddingStart: 2,
    paddingEnd: 2,
    overscan: 8,
    initialOffset: () =>
      current < 0
        ? 0
        : Math.max(
            0,
            rows.slice(0, current).reduce((top, row) => top + rowHeight(row), 2) +
              (44 - LIST_HEIGHT) / 2,
          ),
    initialRect: { width: 256, height: LIST_HEIGHT },
  })

  useImperativeHandle(ref, () => ({
    reveal: (index) =>
      virtualizer.scrollToIndex(
        rows.findIndex((row) => 'model' in row && row.index === index),
        { align: 'auto' },
      ),
  }))

  if (rows.length === 0) return null
  return (
    <ScrollArea
      className='max-h-72 min-w-0 overflow-hidden'
      viewportClassName='h-auto max-h-72 min-w-0 overscroll-contain'
      viewportRef={viewport}
    >
      <div className='relative w-full min-w-0' style={{ height: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map((item) => {
          const row = rows[item.index]
          if (!row) return null
          const place = { transform: `translateY(${item.start}px)` }
          if (!('model' in row)) {
            return (
              <div
                key={item.key}
                role='presentation'
                className='absolute top-0 left-0 flex h-6 w-full items-end truncate px-2 pb-0.5 text-[10px] font-medium text-muted-foreground'
                style={place}
              >
                {vendorName(row.vendor, t)}
              </div>
            )
          }
          const ctx = formatContextShort(row.model.context_window)
          const provider = vendorName(row.model.vendor, t)
          return (
            <ComboboxItem
              key={item.key}
              index={row.index}
              value={row.model}
              aria-label={t('modelPicker.useModel', {
                model: row.model.name,
                provider,
              })}
              aria-setsize={matches.length}
              aria-posinset={row.index + 1}
              data-index={item.index}
              ref={virtualizer.measureElement}
              className='absolute top-0 left-0 py-1.5'
              style={place}
            >
              <div className='flex min-w-0 flex-1 flex-col gap-0.5'>
                <span className='min-w-0 truncate text-[11px] font-medium wrap-anywhere'>
                  {row.model.name}
                </span>
                <span className='flex items-center gap-1.5 text-[9px] text-muted-foreground'>
                  <span className='truncate'>{provider}</span>
                  {ctx && <span className='shrink-0 tabular-nums'>· {ctx}</span>}
                  {row.model.images && (
                    <Eye
                      className='size-2.5 shrink-0 text-muted-foreground/80'
                      aria-hidden='true'
                    />
                  )}
                  {row.model.reasoning && (
                    <Brain
                      className='size-2.5 shrink-0 text-muted-foreground/80'
                      aria-hidden='true'
                    />
                  )}
                  {row.model.tools && (
                    <Wrench
                      className='size-2.5 shrink-0 text-muted-foreground/80'
                      aria-hidden='true'
                    />
                  )}
                </span>
              </div>
            </ComboboxItem>
          )
        })}
      </div>
    </ScrollArea>
  )
}
