export type CatalogPart = {
  id: string
  name: string
  category: 'Mattoncini' | 'Piastre' | 'Elementi inclinati' | 'Tecnici' | 'Altri'
  widthStuds: number
  lengthStuds: number
  heightPlates: number
  profile: 'solid' | 'plate' | 'slope' | 'technic' | 'special'
  description: string
}

// Geometrie indicative in unità LEGO: 1 stud = 8 mm; 1 plate = 3,2 mm.
// Sono profili generici per il prototipo, non codici prodotto o identificazioni ufficiali.
export const PART_CATALOG: CatalogPart[] = [
  { id: 'brick-2x4', name: 'Mattoncino 2×4', category: 'Mattoncini', widthStuds: 2, lengthStuds: 4, heightPlates: 3, profile: 'solid', description: 'Mattoncino standard rettangolare' },
  { id: 'brick-2x3', name: 'Mattoncino 2×3', category: 'Mattoncini', widthStuds: 2, lengthStuds: 3, heightPlates: 3, profile: 'solid', description: 'Mattoncino standard rettangolare' },
  { id: 'brick-2x2', name: 'Mattoncino 2×2', category: 'Mattoncini', widthStuds: 2, lengthStuds: 2, heightPlates: 3, profile: 'solid', description: 'Mattoncino standard quadrato' },
  { id: 'brick-1x4', name: 'Mattoncino 1×4', category: 'Mattoncini', widthStuds: 1, lengthStuds: 4, heightPlates: 3, profile: 'solid', description: 'Mattoncino standard stretto' },
  { id: 'brick-1x2', name: 'Mattoncino 1×2', category: 'Mattoncini', widthStuds: 1, lengthStuds: 2, heightPlates: 3, profile: 'solid', description: 'Mattoncino standard stretto' },
  { id: 'brick-1x1', name: 'Mattoncino 1×1', category: 'Mattoncini', widthStuds: 1, lengthStuds: 1, heightPlates: 3, profile: 'solid', description: 'Mattoncino standard singolo' },
  { id: 'plate-2x4', name: 'Piastra 2×4', category: 'Piastre', widthStuds: 2, lengthStuds: 4, heightPlates: 1, profile: 'plate', description: 'Piastra sottile rettangolare' },
  { id: 'plate-2x2', name: 'Piastra 2×2', category: 'Piastre', widthStuds: 2, lengthStuds: 2, heightPlates: 1, profile: 'plate', description: 'Piastra sottile quadrata' },
  { id: 'plate-1x4', name: 'Piastra 1×4', category: 'Piastre', widthStuds: 1, lengthStuds: 4, heightPlates: 1, profile: 'plate', description: 'Piastra sottile stretta' },
  { id: 'plate-1x2', name: 'Piastra 1×2', category: 'Piastre', widthStuds: 1, lengthStuds: 2, heightPlates: 1, profile: 'plate', description: 'Piastra sottile stretta' },
  { id: 'plate-1x1', name: 'Piastra 1×1', category: 'Piastre', widthStuds: 1, lengthStuds: 1, heightPlates: 1, profile: 'plate', description: 'Piastra sottile singola' },
  { id: 'slope-45-2x2', name: 'Pendenza 45° 2×2', category: 'Elementi inclinati', widthStuds: 2, lengthStuds: 2, heightPlates: 3, profile: 'slope', description: 'Elemento inclinato generico' },
  { id: 'slope-45-2x1', name: 'Pendenza 45° 2×1', category: 'Elementi inclinati', widthStuds: 2, lengthStuds: 1, heightPlates: 3, profile: 'slope', description: 'Elemento inclinato compatto' },
  { id: 'technic-1x2-hole', name: 'Mattoncino Technic 1×2 con foro', category: 'Tecnici', widthStuds: 1, lengthStuds: 2, heightPlates: 3, profile: 'technic', description: 'Elemento con foro laterale' },
  { id: 'tile-2x2', name: 'Tile liscia 2×2', category: 'Altri', widthStuds: 2, lengthStuds: 2, heightPlates: 1, profile: 'special', description: 'Piastra senza stud superiori' },
]