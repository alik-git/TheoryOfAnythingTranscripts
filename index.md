---
layout: home
title: Episode Transcripts for the Theory of Anything Podcast
nav_order: 1
---

# Episode Transcripts for the Theory of Anything Podcast

> Unofficial AI-generated transcripts. These may contain mistakes.

## Links To The Podcast

[Spotify](https://open.spotify.com/show/0bmymUJs50SVO1WkqfrccB) / [Apple Podcasts](https://podcasts.apple.com/us/podcast/the-theory-of-anything/id1503194218) / [YouTube](https://www.youtube.com/@theoryofanything6137)

## Episodes

{% assign episode_pages = site.pages | where_exp: "p", "p.url contains '/episodes/' and p.name != 'index.md'" | sort: "nav_order" | reverse %}
{% if episode_pages.size > 0 %}
{% for p in episode_pages %}
- [{{ p.title }}]({{ p.url | relative_url }})
{% endfor %}
{% else %}
- No episode pages published yet.
{% endif %}

- [Full Episodes Section](./episodes/)

## Search

Use the built-in search box in the top-right to search all indexed pages.

## About

This was a vibecoding project for [Ali](https://alihkw.com) for fun. The code is available here: [TheoryOfAnythingTranscripts](https://github.com/alik-git/TheoryOfAnythingTranscripts).
