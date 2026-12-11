import { withBase } from 'vitepress'

export function chapterHref(route: string, locale: 'en' | 'ja') {
  return withBase(`/${locale === 'ja' ? 'ja/' : ''}${route}`)
}
