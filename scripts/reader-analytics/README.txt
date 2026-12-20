Book readership

GitHub Pages serves the book. This directory is a separate static Vercel
project with Web Analytics enabled. Its package declares the analytics SDK
so Vercel provisions the built-in script and collection routes at build time.
The /book/view rewrite handles cross-origin JSON requests from the book.
Keep its destination on this same Vercel project. There is no custom database.

The theme loads the script only on https://design.babushkai.com, and only
after checking browser privacy settings. Inspect the project's Analytics
tab for aggregate visitors, pages, referrers, countries and devices. Paths
under /ja/ belong to the Japanese edition.

Deploy only this directory to the sdp-readers-babushkai project if its
files change. Keep the deployment independent of the book. Validate a real
navigation in the network panel (POST /book/view) and confirm the path in
Web Analytics. Automated browsers and content blockers may suppress visits.
To stop collection, disable Web Analytics for this project in Vercel.
