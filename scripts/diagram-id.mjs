import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'

const read = file => readFileSync(new URL('../.vitepress/' + file, import.meta.url), 'utf8')
export const styles = read('diagram.css')
export const theme = JSON.parse(read('mermaid-theme.json'))
theme.themeVariables.fontFamily = "Charter, Georgia, 'Noto Serif JP', serif"
theme.themeCSS = ''
theme.quadrantChart = { width: 720, height: 680, pointTextPadding: 8 }
theme.flowchart = { htmlLabels: false, curve: 'linear', nodeSpacing: 38, rankSpacing: 54 }
theme.sequence = { actorFontFamily: theme.themeVariables.fontFamily,
  messageFontFamily: theme.themeVariables.fontFamily, noteFontFamily: theme.themeVariables.fontFamily }

export const diagramId = source => createHash('sha256')
  .update(JSON.stringify(theme)).update(styles).update(source.trim()).digest('hex').slice(0, 20)
