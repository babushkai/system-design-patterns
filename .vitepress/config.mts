import type { HeadConfig } from 'vitepress'
import { defineConfig } from 'vitepress'
import { diagramId, illustration, plateFor } from '../scripts/diagram-id.mjs'
import bookManifest from '../book.manifest.json'

/**
 * Part and chapter order lives in `book.manifest.json`, the same file that drives the
 * PDF/EPUB build (`scripts/book_structure.py --chapters`) and the README table of
 * contents. Add a chapter there and every surface below follows it.
 */
type Locale = 'en' | 'ja'
type LocalizedTitle = Record<Locale, string>
type BookChapter = { route: string; title: LocalizedTitle }
type BookPart = {
  number: number
  dir: string
  title: LocalizedTitle
  chapters: BookChapter[]
}

const parts = (bookManifest as unknown as { parts: BookPart[] }).parts

const routeLink = (route: string, locale: Locale) => `/${locale === 'ja' ? 'ja/' : ''}${route}`

const sidebarFor = (locale: Locale) =>
  parts.map((part, index) => ({
    text: `${part.number}. ${part.title[locale]}`,
    // The first part stays open so the book opens on its foundations.
    collapsed: index > 0,
    items: part.chapters.map(chapter => ({
      text: chapter.title[locale],
      link: routeLink(chapter.route, locale)
    }))
  }))

const sidebarEN = sidebarFor('en')
const sidebarJA = sidebarFor('ja')
const firstChapterLink = (locale: Locale) => routeLink(parts[0].chapters[0].route, locale)

const SITE_URL = 'https://design.babushkai.com'
const SHARE_IMAGE = `${SITE_URL}/art/systems-constellation-960.webp`

/**
 * One canonical URL per page so a shared chapter, a `?highlight=` search hand-off, and a
 * tracked link all resolve to the same entry in the index. Directory pages keep the
 * trailing slash because that is the form the host actually serves.
 */
const canonicalHref = (relativePath: string) => {
  const clean = relativePath.replace(/\.md$/, '')
  if (/(^|\/)index$/.test(clean)) {
    return clean === 'index' ? `${SITE_URL}/` : `${SITE_URL}/${clean.replace(/\/index$/, '')}/`
  }
  return `${SITE_URL}/${clean}`
}

export default defineConfig({
  title: 'System Design Patterns',
  description: 'An architecture fieldbook for reliable distributed, data, ML, and AI systems',

  // Base URL for the custom domain
  base: '/',

  // README is the repository landing page, not a localized documentation route.
  srcExclude: ['README.md'],

  // Generated-link integrity is checked after every production build.
  ignoreDeadLinks: true,

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', sizes: 'any', href: '/favicon-book.svg' }],
    ['meta', { name: 'theme-color', content: '#f3efe6', media: '(prefers-color-scheme: light)' }],
    ['meta', { name: 'theme-color', content: '#151411', media: '(prefers-color-scheme: dark)' }],
    ['meta', { name: 'color-scheme', content: 'light dark' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:description', content: 'An architecture fieldbook for reliable distributed, data, ML, and AI systems.' }],
    ['meta', { property: 'og:image', content: SHARE_IMAGE }],
    ['meta', { property: 'og:image:alt', content: 'Constellation diagram of the systems covered by the fieldbook.' }],
    ['meta', { name: 'twitter:card', content: 'summary' }],
    ['meta', { name: 'twitter:image', content: SHARE_IMAGE }],
  ],

  // Chapter titles, canonical URLs, and share cards are per page, not site-wide constants.
  transformHead({ pageData }) {
    if (pageData.relativePath === '404.md') return []

    const url = canonicalHref(pageData.relativePath)
    const tags: HeadConfig[] = [
      ['link', { rel: 'canonical', href: url }],
      ['meta', { property: 'og:url', content: url }]
    ]
    if (pageData.title) {
      tags.push(['meta', { property: 'og:title', content: pageData.title }])
    }
    return tags
  },

  locales: {
    root: {
      label: 'English',
      lang: 'en',
      themeConfig: {
        nav: [
          { text: 'Read', link: firstChapterLink('en') },
          { text: 'PDF / EPUB', link: 'https://github.com/babushkai/system-design-patterns/releases/latest' },
        ],
        sidebar: { '/': sidebarEN },
        editLink: {
          pattern: 'https://github.com/babushkai/system-design-patterns/edit/main/:path',
          text: 'Edit this page on GitHub'
        },
        docFooter: {
          prev: 'Previous',
          next: 'Next'
        },
        returnToTopLabel: 'Back to top',
        footer: {
          message: 'A practical reference for distributed system design. Released under the MIT License.',
          copyright: 'Copyright 2024-present Babushkai'
        },
      }
    },
    ja: {
      label: '日本語',
      lang: 'ja',
      themeConfig: {
        nav: [
          { text: '読む', link: firstChapterLink('ja') },
          { text: 'PDF / EPUB', link: 'https://github.com/babushkai/system-design-patterns/releases/latest' },
        ],
        sidebar: { '/ja/': sidebarJA },
        editLink: {
          pattern: 'https://github.com/babushkai/system-design-patterns/edit/main/:path',
          text: 'GitHubでこのページを編集'
        },
        docFooter: { prev: '前へ', next: '次へ' },
        returnToTopLabel: 'トップに戻る',
        outline: { level: 2, label: 'このページの内容' },
        footer: {
          message: 'MITライセンスの下で公開。Babushkaiコミュニティが構築。',
          copyright: 'Copyright 2024-present Babushkai'
        },
      }
    }
  },

  themeConfig: {
    siteTitle: 'System Design Patterns',
    logo: {
      src: '/favicon-book.svg',
      alt: ''
    },

    socialLinks: [
      { icon: 'github', link: 'https://github.com/babushkai/system-design-patterns' }
    ],

    search: {
      provider: 'local'
    },

    outline: {
      level: 2,
      label: 'On this page'
    }
  },

  markdown: {
    config(md) {
      const fence = md.renderer.rules.fence!
      md.renderer.rules.fence = (tokens, index, options, env, self) => {
        const token = tokens[index]
        if (token.info.trim() !== 'mermaid') return fence(tokens, index, options, env, self)

        const plate = plateFor(token.content)
        const src = '/diagrams/' + (plate?.id ?? diagramId(token.content)) + '.svg'
        // Reserve space for lazy illustrations so deep links below them stay in view.
        const size = illustration(token.content)?.match(/<svg\b[^>]*\bwidth="(\d+)"\s+height="(\d+)"/)
        const dimensions = size ? ` width="${size[1]}" height="${size[2]}"` : ''
        const heading = tokens.slice(0, index).reverse().find(t => t.type === 'heading_open')
        const title = heading ? tokens[tokens.indexOf(heading) + 1].content : ''
        const ja = env.relativePath?.startsWith('ja/')
        const label = ja ? '図を拡大' : 'Enlarge diagram'
        const number = tokens.slice(0, index + 1).filter(t => t.type === 'fence' && t.info.trim() === 'mermaid').length
        const caption = (ja ? '図 ' : 'Fig. ') + String(number).padStart(2, '0')
        const alt = md.utils.escapeHtml(plate?.title || title || label)
        return `<button class="diagram" type="button" aria-label="${label} — ${alt}"><span class="diagram-caption" aria-hidden="true"><b>${caption}</b>${md.utils.escapeHtml(title)}</span><img src="${src}" alt="${alt}"${dimensions} loading="lazy"></button>\n`
      }
    },
    math: true,
    lineNumbers: true,
    theme: {
      light: 'github-light',
      dark: 'github-dark'
    }
  },

  lastUpdated: true,
  cleanUrls: true,
})
