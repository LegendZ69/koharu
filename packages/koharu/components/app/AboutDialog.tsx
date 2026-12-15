'use client'

import { useQuery } from '@tanstack/react-query'
import { getVersion } from '@tauri-apps/api/app'
import { History, RefreshCw } from 'lucide-react'
import Image from 'next/image'
import { useTranslation } from 'react-i18next'

import { checkForUpdates, openVersionHistory } from '@/components/app/Updater'
import { commands } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@koharu/ui/components/dialog'

const author = 'Mayo Takanashi'

export function AboutDialog({
  open,
  onOpenChange,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  const { t } = useTranslation()
  // `null` when the version can't be read, which About says without a toast.
  const version = useQuery({
    queryKey: ['version'],
    queryFn: () => getVersion().catch(() => null),
    enabled: open,
  }).data
  const buildInfo = useQuery({
    queryKey: ['buildInfo'],
    queryFn: () => commands.getBuildInfo().catch(() => null),
    enabled: open,
  }).data

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className='gap-4 p-5 sm:max-w-sm'>
        <div className='flex items-center gap-3'>
          <div className='grid size-12 shrink-0 place-items-center rounded-xl bg-primary/10'>
            <Image src='/icon.png' alt='' width={30} height={30} priority />
          </div>
          <DialogHeader className='min-w-0 gap-1'>
            <DialogTitle className='text-[15px]'>Koharu</DialogTitle>
            <DialogDescription className='text-[11px]'>{t('about.description')}</DialogDescription>
          </DialogHeader>
        </div>

        <dl className='grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 border-t border-border/70 pt-3 text-[11px]'>
          <dt className='text-muted-foreground'>{t('about.version')}</dt>
          <dd className='text-right font-medium'>
            {version === null ? t('about.unavailable') : (version ?? t('common.loading'))}
          </dd>
          {buildInfo?.branch && (
            <>
              <dt className='text-muted-foreground'>{t('about.branch')}</dt>
              <dd className='text-right font-mono font-medium'>{buildInfo.branch}</dd>
            </>
          )}
          {buildInfo?.shortCommit && (
            <>
              <dt className='text-muted-foreground'>{t('about.commit')}</dt>
              <dd className='text-right font-mono font-medium'>
                {buildInfo.shortCommit}
                {buildInfo.dirty ? ` (${t('about.dirty')})` : ''}
              </dd>
            </>
          )}
          {buildInfo?.localAheadOfBuild && buildInfo.localShortCommit && (
            <>
              <dt className='text-muted-foreground'>{t('about.localCheckout')}</dt>
              <dd className='text-right font-mono font-medium'>
                {buildInfo.localShortCommit}
                {buildInfo.localDirty ? ` (${t('about.dirty')})` : ''}
              </dd>
            </>
          )}
          {buildInfo?.upstreamBaseCommit && (
            <>
              <dt className='text-muted-foreground'>{t('about.upstreamBase')}</dt>
              <dd className='text-right font-mono font-medium'>
                {buildInfo.upstreamBaseCommit.slice(0, 7)}
              </dd>
            </>
          )}
          <dt className='text-muted-foreground'>{t('about.author')}</dt>
          <dd className='text-right font-medium'>{author}</dd>
        </dl>

        <div className='flex items-center gap-2 border-t border-border/70 pt-3'>
          <Button
            type='button'
            size='sm'
            variant='outline'
            className='flex-1 gap-1.5 text-[11px]'
            onClick={() => {
              onOpenChange(false)
              void checkForUpdates(true)
            }}
          >
            <RefreshCw className='size-3.5' />
            {t('about.checkForUpdates')}
          </Button>
          <Button
            type='button'
            size='sm'
            variant='outline'
            className='flex-1 gap-1.5 text-[11px]'
            onClick={() => {
              onOpenChange(false)
              openVersionHistory()
            }}
          >
            <History className='size-3.5' />
            {t('about.versionHistory')}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  )
}
