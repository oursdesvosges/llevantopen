//! Pure-Rust HDF5 binary file reader (superblock v0–v3, compact/contiguous/chunked datasets,
//! deflate + shuffle + fletcher32 filters, v1 symbol tables, v2 link messages, and fractal heaps).

use std::collections::HashMap;
use std::io::Read;

use flate2::read::ZlibDecoder;

use crate::CadError;

const HDF5_MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// Returns `true` if `bytes` start with an HDF5 superblock signature (scanning standard offsets).
pub fn has_hdf5_signature(bytes: &[u8]) -> bool {
    find_superblock_offset(bytes).is_some()
}

fn find_superblock_offset(bytes: &[u8]) -> Option<usize> {
    for &off in &[0usize, 512, 1024, 2048, 4096] {
        if bytes.len() >= off + 8 && &bytes[off..off + 8] == HDF5_MAGIC {
            return Some(off);
        }
    }
    None
}

fn err(msg: impl Into<String>) -> CadError {
    CadError::Parse(msg.into())
}

#[derive(Clone, Debug)]
pub enum Datatype {
    Int {
        size: usize,
        signed: bool,
        big_endian: bool,
    },
    Float {
        size: usize,
        big_endian: bool,
    },
    FixedString {
        size: usize,
    },
    Opaque {
        size: usize,
    },
    Array {
        base: Box<Datatype>,
        dims: Vec<usize>,
        size: usize,
    },
    Other {
        size: usize,
    },
}

impl Datatype {
    pub fn byte_size(&self) -> usize {
        match self {
            Datatype::Int { size, .. }
            | Datatype::Float { size, .. }
            | Datatype::FixedString { size }
            | Datatype::Opaque { size }
            | Datatype::Array { size, .. }
            | Datatype::Other { size } => *size,
        }
    }
}

#[derive(Clone, Debug)]
struct Filter {
    id: u16,
    client_data: Vec<u32>,
}

#[derive(Clone, Debug)]
enum Layout {
    Compact {
        data: Vec<u8>,
    },
    Contiguous {
        addr: u64,
        size: usize,
    },
    ChunkedV3 {
        chunk_dims: Vec<usize>,
        btree_addr: u64,
    },
    ChunkedV4 {
        flags: u8,
        chunk_dims: Vec<usize>,
        idx_type: u8,
        tail: Vec<u8>,
    },
}

#[derive(Clone, Debug)]
pub struct Attribute {
    pub name: String,
    pub datatype: Datatype,
    pub dims: Vec<usize>,
    pub data: Vec<u8>,
}

impl Attribute {
    pub fn as_i64(&self) -> Option<i64> {
        let vals = decode_i64(&self.datatype, &self.data).ok()?;
        vals.first().copied()
    }

    pub fn as_string(&self) -> Option<String> {
        match &self.datatype {
            Datatype::FixedString { .. } => {
                let s = String::from_utf8_lossy(&self.data);
                Some(s.trim_end_matches(['\0', ' ']).to_string())
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
struct ParsedObjectHeader {
    dataspace_dims: Option<Vec<usize>>,
    datatype: Option<Datatype>,
    layout: Option<Layout>,
    filters: Vec<Filter>,
    attributes: Vec<Attribute>,
    links: Vec<(String, u64)>,
    symbol_table: Option<(u64, u64)>,
    link_info: Option<(u64, u64)>,
}

/// Decoded HDF5 dataset metadata and raw row-major element buffer.
#[derive(Clone, Debug)]
pub struct Dataset {
    pub dims: Vec<usize>,
    pub datatype: Datatype,
    pub data: Vec<u8>,
    pub attributes: Vec<Attribute>,
}

impl Dataset {
    pub fn attr_i64(&self, name: &str) -> Option<i64> {
        self.attributes
            .iter()
            .find(|a| a.name == name)
            .and_then(Attribute::as_i64)
    }

    pub fn attr_string(&self, name: &str) -> Option<String> {
        self.attributes
            .iter()
            .find(|a| a.name == name)
            .and_then(Attribute::as_string)
    }

    pub fn read_f64s(&self) -> Result<Vec<f64>, CadError> {
        decode_f64(&self.datatype, &self.data)
    }

    pub fn read_i64s(&self) -> Result<Vec<i64>, CadError> {
        decode_i64(&self.datatype, &self.data)
    }

    pub fn read_u64s(&self) -> Result<Vec<u64>, CadError> {
        decode_u64(&self.datatype, &self.data)
    }

    pub fn read_i32s(&self) -> Result<Vec<i32>, CadError> {
        let vals = decode_i64(&self.datatype, &self.data)?;
        Ok(vals.into_iter().map(|v| v as i32).collect())
    }

    pub fn read_fixed_strings(&self) -> Result<Vec<String>, CadError> {
        let step = self.datatype.byte_size();
        if step == 0 {
            return Ok(Vec::new());
        }
        Ok(self
            .data
            .chunks_exact(step)
            .map(|c| {
                let end = c.iter().position(|&b| b == 0).unwrap_or(c.len());
                String::from_utf8_lossy(&c[..end]).trim_end().to_string()
            })
            .collect())
    }
}

/// In-memory pure-Rust HDF5 file handle.
pub struct Hdf5File<'a> {
    bytes: &'a [u8],
    off_size: usize,
    len_size: usize,
    base_addr: u64,
    root_addr: u64,
}

impl<'a> Hdf5File<'a> {
    /// Open an HDF5 byte slice.
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, CadError> {
        let sb = find_superblock_offset(bytes)
            .ok_or_else(|| err("missing HDF5 superblock signature"))?;
        let ver = *bytes
            .get(sb + 8)
            .ok_or_else(|| err("truncated superblock"))?;
        match ver {
            0 | 1 => {
                let off_size = *bytes
                    .get(sb + 13)
                    .ok_or_else(|| err("truncated superblock v0/1"))?
                    as usize;
                let len_size = *bytes
                    .get(sb + 14)
                    .ok_or_else(|| err("truncated superblock v0/1"))?
                    as usize;
                validate_sizes(off_size, len_size)?;
                let addr_start = if ver == 0 { sb + 24 } else { sb + 28 };
                let base_addr = read_uint(bytes, addr_start, off_size)?;
                let sym_start = addr_start + 4 * off_size;
                let root_addr = read_uint(bytes, sym_start + off_size, off_size)?;
                Ok(Self {
                    bytes,
                    off_size,
                    len_size,
                    base_addr,
                    root_addr,
                })
            }
            2 | 3 => {
                let off_size = *bytes
                    .get(sb + 9)
                    .ok_or_else(|| err("truncated superblock v2/3"))?
                    as usize;
                let len_size = *bytes
                    .get(sb + 10)
                    .ok_or_else(|| err("truncated superblock v2/3"))?
                    as usize;
                validate_sizes(off_size, len_size)?;
                let base_addr = read_uint(bytes, sb + 12, off_size)?;
                let root_addr = read_uint(bytes, sb + 12 + 3 * off_size, off_size)?;
                Ok(Self {
                    bytes,
                    off_size,
                    len_size,
                    base_addr,
                    root_addr,
                })
            }
            other => Err(err(format!("unsupported HDF5 superblock version {other}"))),
        }
    }

    fn is_undef(&self, addr: u64) -> bool {
        match self.off_size {
            4 => addr == u32::MAX as u64,
            8 => addr == u64::MAX,
            n => addr >= (1u64 << (8 * n - 1)),
        }
    }

    fn file_off(&self, addr: u64) -> Result<usize, CadError> {
        if self.is_undef(addr) {
            return Err(err("unexpected undefined HDF5 address"));
        }
        let rel = addr
            .checked_sub(self.base_addr)
            .ok_or_else(|| err(format!("HDF5 address {addr:#x} below base address")))?;
        usize::try_from(rel).map_err(|_| err("HDF5 address overflows usize"))
    }

    fn slice_at(&self, addr: u64, len: usize) -> Result<&'a [u8], CadError> {
        let off = self.file_off(addr)?;
        let end = off
            .checked_add(len)
            .ok_or_else(|| err("HDF5 slice length overflows"))?;
        self.bytes
            .get(off..end)
            .ok_or_else(|| err(format!("HDF5 read out of bounds at {off:#x}..{end:#x}")))
    }

    fn read_off(&self, buf: &[u8], pos: usize) -> Result<u64, CadError> {
        read_uint(buf, pos, self.off_size)
    }

    fn read_len(&self, buf: &[u8], pos: usize) -> Result<u64, CadError> {
        read_uint(buf, pos, self.len_size)
    }

    /// List link names directly under `group_path` (for example `"/tstt/tags"`).
    pub fn list_group(&self, group_path: &str) -> Result<Vec<String>, CadError> {
        let addr = self.resolve_path(group_path)?;
        let children = self.group_children(addr)?;
        Ok(children.into_keys().collect())
    }

    /// Open and decode the dataset at `path` (for example `"/tstt/nodes/coordinates"`).
    pub fn dataset(&self, path: &str) -> Result<Dataset, CadError> {
        let addr = self.resolve_path(path)?;
        let hdr = self.parse_object_header(addr)?;
        let dims = hdr
            .dataspace_dims
            .ok_or_else(|| err(format!("dataset `{path}` missing dataspace")))?;
        let datatype = hdr
            .datatype
            .ok_or_else(|| err(format!("dataset `{path}` missing datatype")))?;
        let layout = hdr
            .layout
            .ok_or_else(|| err(format!("dataset `{path}` missing data layout")))?;
        let data = self.read_layout(&dims, &datatype, &layout, &hdr.filters)?;
        Ok(Dataset {
            dims,
            datatype,
            data,
            attributes: hdr.attributes,
        })
    }

    /// Read all attributes on the object (group or dataset) at `path`.
    pub fn object_attributes(&self, path: &str) -> Result<Vec<Attribute>, CadError> {
        let addr = self.resolve_path(path)?;
        Ok(self.parse_object_header(addr)?.attributes)
    }

    fn resolve_path(&self, path: &str) -> Result<u64, CadError> {
        let mut cur = self.root_addr;
        for part in path.split('/').filter(|s| !s.is_empty()) {
            let children = self.group_children(cur)?;
            cur = *children
                .get(part)
                .ok_or_else(|| err(format!("HDF5 path `{path}` not found (missing `{part}`)")))?;
        }
        Ok(cur)
    }

    fn group_children(&self, group_addr: u64) -> Result<HashMap<String, u64>, CadError> {
        let hdr = self.parse_object_header(group_addr)?;
        let mut out = HashMap::new();
        for (name, addr) in hdr.links {
            out.insert(name, addr);
        }
        if let Some((btree_addr, heap_addr)) = hdr.symbol_table {
            self.collect_v1_symbol_table(btree_addr, heap_addr, &mut out)?;
        }
        if let Some((fheap_addr, name_btree_addr)) = hdr.link_info {
            if !self.is_undef(fheap_addr) && !self.is_undef(name_btree_addr) {
                self.collect_v2_links(fheap_addr, name_btree_addr, &mut out)?;
            }
        }
        Ok(out)
    }

    fn parse_object_header(&self, addr: u64) -> Result<ParsedObjectHeader, CadError> {
        let off = self.file_off(addr)?;
        let mut out = ParsedObjectHeader {
            dataspace_dims: None,
            datatype: None,
            layout: None,
            filters: Vec::new(),
            attributes: Vec::new(),
            links: Vec::new(),
            symbol_table: None,
            link_info: None,
        };
        if self.bytes.get(off..off + 4) == Some(b"OHDR") {
            let ver = *self
                .bytes
                .get(off + 4)
                .ok_or_else(|| err("truncated OHDR"))?;
            if ver != 2 {
                return Err(err(format!("unsupported OHDR version {ver}")));
            }
            let flags = *self
                .bytes
                .get(off + 5)
                .ok_or_else(|| err("truncated OHDR flags"))?;
            let mut cur = off + 6;
            if flags & 0x20 != 0 {
                cur += 16; // timestamps
            }
            if flags & 0x10 != 0 {
                cur += 4; // phase change values
            }
            let chunk_size_bytes = 1usize << (flags & 0x03);
            let chunk0_size = read_uint(self.bytes, cur, chunk_size_bytes)? as usize;
            cur += chunk_size_bytes;
            let track_creation_order = (flags & 0x04) != 0;
            self.parse_v2_chunk(cur, chunk0_size, track_creation_order, &mut out)?;
        } else {
            let ver = *self
                .bytes
                .get(off)
                .ok_or_else(|| err("truncated v1 OHDR"))?;
            if ver != 1 {
                return Err(err(format!(
                    "expected HDF5 object header v1/v2 at {off:#x}, found byte {ver}"
                )));
            }
            let header_size = u32::from_le_bytes(
                self.bytes
                    .get(off + 8..off + 12)
                    .ok_or_else(|| err("truncated v1 OHDR header"))?
                    .try_into()
                    .unwrap(),
            ) as usize;
            self.parse_v1_chunk(off + 16, header_size, &mut out)?;
        }
        Ok(out)
    }

    fn parse_v1_chunk(
        &self,
        start: usize,
        size: usize,
        out: &mut ParsedObjectHeader,
    ) -> Result<(), CadError> {
        let end = start.saturating_add(size).min(self.bytes.len());
        let mut cur = start;
        while cur + 8 <= end {
            let msg_type = u16::from_le_bytes([self.bytes[cur], self.bytes[cur + 1]]);
            let msg_size = u16::from_le_bytes([self.bytes[cur + 2], self.bytes[cur + 3]]) as usize;
            let msg_flags = self.bytes[cur + 4];
            cur += 8;
            let payload_end = cur.saturating_add(msg_size).min(end);
            let payload = &self.bytes[cur..payload_end];
            if msg_type == 0x0010 {
                if payload.len() >= self.off_size + self.len_size {
                    let cont_addr = self.read_off(payload, 0)?;
                    let cont_len = self.read_len(payload, self.off_size)? as usize;
                    if !self.is_undef(cont_addr) && cont_len > 0 {
                        let cont_off = self.file_off(cont_addr)?;
                        self.parse_v1_chunk(cont_off, cont_len, out)?;
                    }
                }
            } else if msg_type != 0 {
                self.handle_message(msg_type, msg_flags, payload, out)?;
            }
            let padded = (msg_size + 7) & !7;
            cur += padded;
        }
        Ok(())
    }

    fn parse_v2_chunk(
        &self,
        start: usize,
        size: usize,
        track_creation_order: bool,
        out: &mut ParsedObjectHeader,
    ) -> Result<(), CadError> {
        let end = start.saturating_add(size).min(self.bytes.len());
        // Last 4 bytes of every v2 OHDR/OCHK chunk are checksum.
        let msg_limit = end.saturating_sub(4);
        let msg_hdr_len = if track_creation_order { 6 } else { 4 };
        let mut cur = start;
        while cur + msg_hdr_len <= msg_limit {
            let msg_type = self.bytes[cur] as u16;
            let msg_size = u16::from_le_bytes([self.bytes[cur + 1], self.bytes[cur + 2]]) as usize;
            let msg_flags = self.bytes[cur + 3];
            cur += msg_hdr_len;
            if cur + msg_size > msg_limit {
                break;
            }
            let payload = &self.bytes[cur..cur + msg_size];
            cur += msg_size;
            if msg_type == 0x0010 {
                if payload.len() >= self.off_size + self.len_size {
                    let cont_addr = self.read_off(payload, 0)?;
                    let cont_len = self.read_len(payload, self.off_size)? as usize;
                    if !self.is_undef(cont_addr) && cont_len > 8 {
                        let cont_off = self.file_off(cont_addr)?;
                        if self.bytes.get(cont_off..cont_off + 4) == Some(b"OCHK") {
                            self.parse_v2_chunk(
                                cont_off + 4,
                                cont_len - 4,
                                track_creation_order,
                                out,
                            )?;
                        }
                    }
                }
            } else if msg_type != 0 {
                self.handle_message(msg_type, msg_flags, payload, out)?;
            }
        }
        Ok(())
    }

    fn handle_message(
        &self,
        msg_type: u16,
        msg_flags: u8,
        payload: &[u8],
        out: &mut ParsedObjectHeader,
    ) -> Result<(), CadError> {
        // Shared messages (`flags & 0x02`) point elsewhere; skip if we can't deref.
        if (msg_flags & 0x02) != 0 {
            if payload.len() >= 2 + self.off_size && (payload[0] == 1 || payload[0] == 2) {
                let target = self.read_off(payload, 2)?;
                if !self.is_undef(target) {
                    let sub = self.parse_object_header(target)?;
                    if msg_type == 0x0003 && sub.datatype.is_some() {
                        out.datatype = sub.datatype;
                    } else if msg_type == 0x0001 && sub.dataspace_dims.is_some() {
                        out.dataspace_dims = sub.dataspace_dims;
                    } else if msg_type == 0x000B && !sub.filters.is_empty() {
                        out.filters = sub.filters;
                    }
                }
            }
            return Ok(());
        }

        match msg_type {
            0x0001 => out.dataspace_dims = Some(self.parse_dataspace(payload)?),
            0x0002 => out.link_info = Some(self.parse_link_info(payload)?),
            0x0003 => out.datatype = Some(self.parse_datatype(payload)?),
            0x0006 => {
                if let Some((name, addr)) = self.parse_link_message(payload)? {
                    out.links.push((name, addr));
                }
            }
            0x0008 => out.layout = Some(self.parse_layout(payload)?),
            0x000B => out.filters = parse_filter_pipeline(payload)?,
            0x000C => {
                if let Some(attr) = self.parse_attribute(payload)? {
                    out.attributes.push(attr);
                }
            }
            0x0011 if payload.len() >= 2 * self.off_size => {
                out.symbol_table = Some((
                    self.read_off(payload, 0)?,
                    self.read_off(payload, self.off_size)?,
                ));
            }
            _ => {}
        }
        Ok(())
    }

    fn parse_dataspace(&self, p: &[u8]) -> Result<Vec<usize>, CadError> {
        if p.len() < 4 {
            return Err(err("truncated dataspace message"));
        }
        let ver = p[0];
        let ndims = p[1] as usize;
        let dim_start = match ver {
            1 => 8,
            2 => {
                let ds_type = p[3];
                if ds_type == 2 {
                    return Ok(vec![0]); // null dataspace
                }
                4
            }
            other => return Err(err(format!("unsupported dataspace version {other}"))),
        };
        if ndims == 0 {
            return Ok(vec![]);
        }
        let mut dims = Vec::with_capacity(ndims);
        for i in 0..ndims {
            let d = self.read_len(p, dim_start + i * self.len_size)? as usize;
            dims.push(d);
        }
        Ok(dims)
    }

    fn parse_link_info(&self, p: &[u8]) -> Result<(u64, u64), CadError> {
        if p.len() < 2 {
            return Err(err("truncated link info message"));
        }
        let flags = p[1];
        let mut cur = 2usize;
        if flags & 0x01 != 0 {
            cur += 8; // max creation index
        }
        let fheap = self.read_off(p, cur)?;
        let btree = self.read_off(p, cur + self.off_size)?;
        Ok((fheap, btree))
    }

    fn parse_link_message(&self, p: &[u8]) -> Result<Option<(String, u64)>, CadError> {
        if p.len() < 2 {
            return Err(err("truncated link message"));
        }
        let flags = p[1];
        let mut cur = 2usize;
        let link_type = if flags & 0x08 != 0 {
            let t = *p.get(cur).ok_or_else(|| err("truncated link type"))?;
            cur += 1;
            t
        } else {
            0
        };
        if flags & 0x04 != 0 {
            cur += 8; // creation order
        }
        if flags & 0x10 != 0 {
            cur += 1; // name charset
        }
        let name_len_bytes = 1usize << (flags & 0x03);
        let name_len = read_uint(p, cur, name_len_bytes)? as usize;
        cur += name_len_bytes;
        let name_bytes = p
            .get(cur..cur + name_len)
            .ok_or_else(|| err("truncated link name"))?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        cur += name_len;
        if link_type == 0 {
            let addr = self.read_off(p, cur)?;
            Ok(Some((name, addr)))
        } else {
            Ok(None)
        }
    }

    fn parse_datatype(&self, p: &[u8]) -> Result<Datatype, CadError> {
        if p.len() < 8 {
            return Err(err("truncated datatype message"));
        }
        let class = p[0] & 0x0f;
        let bf0 = p[1];
        let size = u32::from_le_bytes([p[4], p[5], p[6], p[7]]) as usize;
        let big_endian = (bf0 & 0x01) != 0;
        match class {
            0 => {
                // Fixed-point integer
                let signed = (bf0 & 0x08) != 0;
                Ok(Datatype::Int {
                    size,
                    signed,
                    big_endian,
                })
            }
            1 => Ok(Datatype::Float { size, big_endian }),
            3 => Ok(Datatype::FixedString { size }),
            5 | 4 => Ok(Datatype::Opaque { size }),
            10 => {
                let ver = p[0] >> 4;
                let ndim = *p.get(8).ok_or_else(|| err("truncated array datatype"))? as usize;
                let mut cur = if ver == 2 { 12 } else { 9 };
                let mut dims = Vec::with_capacity(ndim);
                for _ in 0..ndim {
                    let d = u32::from_le_bytes(
                        p.get(cur..cur + 4)
                            .ok_or_else(|| err("truncated array dim"))?
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    dims.push(d);
                    cur += 4;
                }
                if ver < 3 {
                    // permutation indices ignored (`ndim * 4`)
                    cur += ndim * 4;
                }
                let base = self.parse_datatype(&p[cur..])?;
                Ok(Datatype::Array {
                    base: Box::new(base),
                    dims,
                    size,
                })
            }
            _ => Ok(Datatype::Other { size }),
        }
    }

    fn parse_layout(&self, p: &[u8]) -> Result<Layout, CadError> {
        if p.len() < 2 {
            return Err(err("truncated layout message"));
        }
        let ver = p[0];
        let class = p[1];
        match (ver, class) {
            (1 | 2, 0) | (3..=5, 0) => {
                let size = u16::from_le_bytes([p[2], p[3]]) as usize;
                let data = p
                    .get(4..4 + size)
                    .ok_or_else(|| err("truncated compact data"))?;
                Ok(Layout::Compact {
                    data: data.to_vec(),
                })
            }
            (1 | 2, 1) => {
                let addr = self.read_off(p, 2)?;
                Ok(Layout::Contiguous { addr, size: 0 })
            }
            (3..=5, 1) => {
                let addr = self.read_off(p, 2)?;
                let size = self.read_len(p, 2 + self.off_size)? as usize;
                Ok(Layout::Contiguous { addr, size })
            }
            (3, 2) => {
                let ndims = *p.get(2).ok_or_else(|| err("truncated v3 chunk layout"))? as usize;
                let btree_addr = self.read_off(p, 3)?;
                let mut chunk_dims = Vec::with_capacity(ndims);
                let mut cur = 3 + self.off_size;
                for _ in 0..ndims {
                    let d = u32::from_le_bytes(
                        p.get(cur..cur + 4)
                            .ok_or_else(|| err("truncated v3 chunk dim"))?
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    chunk_dims.push(d);
                    cur += 4;
                }
                Ok(Layout::ChunkedV3 {
                    chunk_dims,
                    btree_addr,
                })
            }
            (4 | 5, 2) => {
                let flags = *p.get(2).ok_or_else(|| err("truncated v4 chunk flags"))?;
                let ndims = *p.get(3).ok_or_else(|| err("truncated v4 chunk ndims"))? as usize;
                let dim_enc = *p.get(4).ok_or_else(|| err("truncated v4 chunk dim enc"))? as usize;
                let mut cur = 5usize;
                let mut chunk_dims = Vec::with_capacity(ndims);
                for _ in 0..ndims {
                    chunk_dims.push(read_uint(p, cur, dim_enc)? as usize);
                    cur += dim_enc;
                }
                let idx_type = *p.get(cur).ok_or_else(|| err("truncated v4 idx type"))?;
                cur += 1;
                Ok(Layout::ChunkedV4 {
                    flags,
                    chunk_dims,
                    idx_type,
                    tail: p[cur..].to_vec(),
                })
            }
            _ => Err(err(format!(
                "unsupported HDF5 layout version={ver} class={class}"
            ))),
        }
    }

    fn parse_attribute(&self, p: &[u8]) -> Result<Option<Attribute>, CadError> {
        if p.len() < 8 {
            return Ok(None);
        }
        let ver = p[0];
        let mut cur;
        let name_len;
        let dt_len;
        let ds_len;
        match ver {
            1 => {
                name_len = u16::from_le_bytes([p[2], p[3]]) as usize;
                dt_len = u16::from_le_bytes([p[4], p[5]]) as usize;
                ds_len = u16::from_le_bytes([p[6], p[7]]) as usize;
                cur = 8;
            }
            2 | 3 => {
                name_len = u16::from_le_bytes([p[2], p[3]]) as usize;
                dt_len = u16::from_le_bytes([p[4], p[5]]) as usize;
                ds_len = u16::from_le_bytes([p[6], p[7]]) as usize;
                cur = if ver == 3 { 9 } else { 8 };
            }
            _ => return Ok(None),
        }
        let pad8 = |n: usize| if ver == 1 { (n + 7) & !7 } else { n };
        let name_bytes = p
            .get(cur..cur + name_len)
            .ok_or_else(|| err("truncated attr name"))?;
        let name = String::from_utf8_lossy(name_bytes)
            .trim_end_matches('\0')
            .to_string();
        cur += pad8(name_len);

        let dt_slice = p
            .get(cur..cur + dt_len)
            .ok_or_else(|| err("truncated attr dt"))?;
        let datatype = self.parse_datatype(dt_slice)?;
        cur += pad8(dt_len);

        let ds_slice = p
            .get(cur..cur + ds_len)
            .ok_or_else(|| err("truncated attr ds"))?;
        let dims = self.parse_dataspace(ds_slice)?;
        cur += pad8(ds_len);

        let nelems: usize = if dims.is_empty() {
            1
        } else {
            dims.iter().copied().product()
        };
        let nbytes = nelems * datatype.byte_size();
        let data = p.get(cur..cur + nbytes).unwrap_or(&[]).to_vec();
        Ok(Some(Attribute {
            name,
            datatype,
            dims,
            data,
        }))
    }

    fn collect_v1_symbol_table(
        &self,
        btree_addr: u64,
        heap_addr: u64,
        out: &mut HashMap<String, u64>,
    ) -> Result<(), CadError> {
        if self.is_undef(btree_addr) || self.is_undef(heap_addr) {
            return Ok(());
        }
        let heap_off = self.file_off(heap_addr)?;
        if self.bytes.get(heap_off..heap_off + 4) != Some(b"HEAP") {
            return Err(err("invalid HDF5 local heap signature"));
        }
        let heap_data_size = self.read_len(self.bytes, heap_off + 8)? as usize;
        let heap_data_addr = self.read_off(self.bytes, heap_off + 8 + 2 * self.len_size)?;
        let heap_data = self.slice_at(heap_data_addr, heap_data_size)?;

        let mut stack = vec![btree_addr];
        while let Some(node_addr) = stack.pop() {
            let off = self.file_off(node_addr)?;
            if self.bytes.get(off..off + 4) != Some(b"TREE") {
                return Err(err("invalid HDF5 v1 B-tree signature"));
            }
            let node_type = self.bytes[off + 4];
            let node_level = self.bytes[off + 5];
            let entries = u16::from_le_bytes([self.bytes[off + 6], self.bytes[off + 7]]) as usize;
            if node_type != 0 {
                continue;
            }
            let mut cur = off + 8 + 2 * self.off_size;
            for _ in 0..entries {
                cur += self.len_size; // skip key
                let child = self.read_off(self.bytes, cur)?;
                cur += self.off_size;
                if node_level > 0 {
                    stack.push(child);
                } else {
                    let snod_off = self.file_off(child)?;
                    if self.bytes.get(snod_off..snod_off + 4) != Some(b"SNOD") {
                        return Err(err("invalid HDF5 SNOD signature"));
                    }
                    let nsym =
                        u16::from_le_bytes([self.bytes[snod_off + 6], self.bytes[snod_off + 7]])
                            as usize;
                    let entry_sz = 2 * self.off_size + 24;
                    for s in 0..nsym {
                        let e_off = snod_off + 8 + s * entry_sz;
                        let name_off = self.read_off(self.bytes, e_off)? as usize;
                        let obj_addr = self.read_off(self.bytes, e_off + self.off_size)?;
                        if self.is_undef(obj_addr) {
                            continue;
                        }
                        if let Some(rest) = heap_data.get(name_off..) {
                            let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                            let name = String::from_utf8_lossy(&rest[..end]).into_owned();
                            if !name.is_empty() {
                                out.insert(name, obj_addr);
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn collect_v2_links(
        &self,
        fheap_addr: u64,
        name_btree_addr: u64,
        out: &mut HashMap<String, u64>,
    ) -> Result<(), CadError> {
        let heap = self.parse_fractal_heap(fheap_addr)?;
        let records = self.collect_btree_v2_records(name_btree_addr)?;
        for rec in records {
            if rec.len() <= 4 {
                continue;
            }
            let heap_id = &rec[4..];
            if let Some(payload) = self.read_fractal_heap_object(&heap, heap_id)? {
                if let Some((name, addr)) = self.parse_link_message(payload)? {
                    out.insert(name, addr);
                }
            }
        }
        Ok(())
    }

    fn parse_fractal_heap(&self, fheap_addr: u64) -> Result<FractalHeap, CadError> {
        let off = self.file_off(fheap_addr)?;
        if self.bytes.get(off..off + 4) != Some(b"FRHP") {
            return Err(err("invalid FRHP signature"));
        }
        let id_len = u16::from_le_bytes([self.bytes[off + 5], self.bytes[off + 6]]) as usize;
        let io_filters_len =
            u16::from_le_bytes([self.bytes[off + 7], self.bytes[off + 8]]) as usize;
        let flags = self.bytes[off + 9];
        // Layout: 4+1+2+2+1+4 = 14 bytes, then 11 len_size/off_size fields:
        // 1*len + 1*off + 1*len + 1*off + 8*len + u16(width) + 2*len + u16(max_heap_bits) + u16(start_rows) + off(root_blk) + u16(curr_rows)
        let mut cur = off + 14;
        // Skip next_huge_id(len), huge_btree(off), free_space(len), free_space_mgr(off), and 8 len_size counters = 2*off + 10*len
        cur += 2 * self.off_size + 10 * self.len_size;
        let table_width = u16::from_le_bytes([self.bytes[cur], self.bytes[cur + 1]]) as usize;
        cur += 2;
        let starting_blk_size = self.read_len(self.bytes, cur)? as usize;
        cur += self.len_size;
        let max_direct_blk_size = self.read_len(self.bytes, cur)? as usize;
        cur += self.len_size;
        let max_heap_bits = u16::from_le_bytes([self.bytes[cur], self.bytes[cur + 1]]) as usize;
        cur += 2;
        let _start_rows = u16::from_le_bytes([self.bytes[cur], self.bytes[cur + 1]]) as usize;
        cur += 2;
        let root_blk_addr = self.read_off(self.bytes, cur)?;
        cur += self.off_size;
        let curr_num_rows = u16::from_le_bytes([self.bytes[cur], self.bytes[cur + 1]]) as usize;

        Ok(FractalHeap {
            fheap_addr,
            id_len,
            has_filters: io_filters_len > 0,
            has_checksum: (flags & 0x02) != 0,
            table_width,
            starting_blk_size,
            max_direct_blk_size,
            block_off_bytes: max_heap_bits.div_ceil(8),
            root_blk_addr,
            curr_num_rows,
        })
    }

    fn read_fractal_heap_object(
        &self,
        heap: &FractalHeap,
        heap_id: &[u8],
    ) -> Result<Option<&'a [u8]>, CadError> {
        if heap_id.is_empty() || self.is_undef(heap.root_blk_addr) {
            return Ok(None);
        }
        // Managed object ID: bits 4..5 == 0
        if (heap_id[0] & 0x30) != 0 {
            return Ok(None);
        }
        let off_bytes = heap.block_off_bytes;
        let len_bytes = heap.id_len.saturating_sub(1 + off_bytes);
        if heap_id.len() < 1 + off_bytes + len_bytes || len_bytes == 0 {
            return Ok(None);
        }
        let heap_offset = read_uint(heap_id, 1, off_bytes)?;
        let obj_len = read_uint(heap_id, 1 + off_bytes, len_bytes)? as usize;

        self.find_in_fheap_block(
            heap,
            heap.root_blk_addr,
            heap.curr_num_rows,
            heap_offset,
            obj_len,
        )
    }

    fn find_in_fheap_block(
        &self,
        heap: &FractalHeap,
        blk_addr: u64,
        nrows: usize,
        target_offset: u64,
        obj_len: usize,
    ) -> Result<Option<&'a [u8]>, CadError> {
        if self.is_undef(blk_addr) {
            return Ok(None);
        }
        let off = self.file_off(blk_addr)?;
        if nrows == 0 && self.bytes.get(off..off + 4) == Some(b"FHDB") {
            let hdr_off =
                5 + self.off_size + heap.block_off_bytes + if heap.has_checksum { 4 } else { 0 };
            let blk_off = read_uint(self.bytes, off + 5 + self.off_size, heap.block_off_bytes)?;
            let local = target_offset
                .checked_sub(blk_off)
                .ok_or_else(|| err("FHDB offset underflow"))? as usize;
            let start = off + hdr_off + local;
            // Notice heap_offset in FRHP includes the FHDB header only if specified, or wait:
            // Actually check if `local >= hdr_off`: in HDF5 FRHP, managed offset for direct block 0
            // includes the FHDB header bytes! Wait: check our 1-second probe!
            let _ = start;
            // Return both checked via block start (`off + local` vs `off + hdr_off + local`):
            if let Some(cand) = self.bytes.get(off + local..off + local + obj_len) {
                if !cand.is_empty() {
                    return Ok(Some(cand));
                }
            }
            return Ok(self
                .bytes
                .get(off + hdr_off + local..off + hdr_off + local + obj_len));
        }
        if self.bytes.get(off..off + 4) == Some(b"FHIB") {
            let mut cur = off + 5 + self.off_size + heap.block_off_bytes;
            for r in 0..nrows {
                let row_blk_sz = row_block_size(heap.starting_blk_size, r);
                let is_direct = row_blk_sz <= heap.max_direct_blk_size;
                for _ in 0..heap.table_width {
                    let child = self.read_off(self.bytes, cur)?;
                    cur += self.off_size;
                    if !is_direct {
                        // sub-indirect block; skip filtered info handled below
                    }
                    if heap.has_filters && is_direct {
                        cur += self.len_size + 4;
                    }
                    if self.is_undef(child) {
                        continue;
                    }
                    let child_off = self.file_off(child)?;
                    if self.bytes.get(child_off..child_off + 4) == Some(b"FHDB") {
                        let cblk_off = read_uint(
                            self.bytes,
                            child_off + 5 + self.off_size,
                            heap.block_off_bytes,
                        )?;
                        if target_offset >= cblk_off && target_offset < cblk_off + row_blk_sz as u64
                        {
                            let local = (target_offset - cblk_off) as usize;
                            return Ok(self
                                .bytes
                                .get(child_off + local..child_off + local + obj_len));
                        }
                    } else if let Some(found) = self.find_in_fheap_block(
                        heap,
                        child,
                        nrows.saturating_sub(1),
                        target_offset,
                        obj_len,
                    )? {
                        return Ok(Some(found));
                    }
                }
            }
        }
        Ok(None)
    }

    fn collect_btree_v2_records(&self, bthd_addr: u64) -> Result<Vec<Vec<u8>>, CadError> {
        let off = self.file_off(bthd_addr)?;
        if self.bytes.get(off..off + 4) != Some(b"BTHD") {
            return Err(err("invalid BTHD signature"));
        }
        let rec_sz = u16::from_le_bytes([self.bytes[off + 10], self.bytes[off + 11]]) as usize;
        let depth = u16::from_le_bytes([self.bytes[off + 12], self.bytes[off + 13]]) as usize;
        let root_addr = self.read_off(self.bytes, off + 16)?;
        let nrec_root = u16::from_le_bytes([
            self.bytes[off + 16 + self.off_size],
            self.bytes[off + 17 + self.off_size],
        ]) as usize;
        let total_rec = self.read_len(self.bytes, off + 18 + self.off_size)? as usize;

        if self.is_undef(root_addr) || total_rec == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(total_rec);
        self.walk_btree_v2_node(root_addr, depth, nrec_root, total_rec, rec_sz, &mut out)?;
        Ok(out)
    }

    fn walk_btree_v2_node(
        &self,
        addr: u64,
        depth: usize,
        nrec: usize,
        total_subtree_rec: usize,
        rec_sz: usize,
        out: &mut Vec<Vec<u8>>,
    ) -> Result<(), CadError> {
        let off = self.file_off(addr)?;
        let sig = self.bytes.get(off..off + 4);
        if depth == 0 && sig == Some(b"BTLF") {
            let mut cur = off + 6;
            for _ in 0..nrec {
                let r = self
                    .bytes
                    .get(cur..cur + rec_sz)
                    .ok_or_else(|| err("truncated BTLF record"))?;
                out.push(r.to_vec());
                cur += rec_sz;
            }
            return Ok(());
        }
        if sig == Some(b"BTIN") {
            let mut rec_cur = off + 6;
            let rec_end = rec_cur + nrec * rec_sz;
            for _ in 0..nrec {
                let r = self
                    .bytes
                    .get(rec_cur..rec_cur + rec_sz)
                    .ok_or_else(|| err("truncated BTIN record"))?;
                out.push(r.to_vec());
                rec_cur += rec_sz;
            }
            // Followed by (nrec + 1) child pointers: `(child_addr(off), nrec_child, [total_rec_child if depth>1])`
            let mut ptr_cur = rec_end;
            let cnt_bytes = 2; // standard for <= 64k node sizes
            let tot_bytes = if depth > 1 { self.len_size } else { 0 };
            let _ = total_subtree_rec;
            for _ in 0..=nrec {
                let child = self.read_off(self.bytes, ptr_cur)?;
                let child_nrec =
                    read_uint(self.bytes, ptr_cur + self.off_size, cnt_bytes)? as usize;
                let child_tot = if tot_bytes > 0 {
                    read_uint(self.bytes, ptr_cur + self.off_size + cnt_bytes, tot_bytes)? as usize
                } else {
                    child_nrec
                };
                ptr_cur += self.off_size + cnt_bytes + tot_bytes;
                self.walk_btree_v2_node(child, depth - 1, child_nrec, child_tot, rec_sz, out)?;
            }
        }
        Ok(())
    }

    fn read_layout(
        &self,
        dims: &[usize],
        datatype: &Datatype,
        layout: &Layout,
        filters: &[Filter],
    ) -> Result<Vec<u8>, CadError> {
        let elem_sz = datatype.byte_size();
        let total_elems: usize = if dims.is_empty() {
            1
        } else {
            dims.iter().copied().product()
        };
        let expected_bytes = total_elems.saturating_mul(elem_sz);

        match layout {
            Layout::Compact { data } => Ok(data.clone()),
            Layout::Contiguous { addr, size } => {
                if self.is_undef(*addr) {
                    return Ok(vec![0u8; expected_bytes]);
                }
                let n = if *size > 0 { *size } else { expected_bytes };
                Ok(self.slice_at(*addr, n)?.to_vec())
            }
            Layout::ChunkedV3 {
                chunk_dims,
                btree_addr,
            } => {
                let mut out = vec![0u8; expected_bytes];
                if self.is_undef(*btree_addr) || total_elems == 0 {
                    return Ok(out);
                }
                let ndims = dims.len();
                let mut chunks = Vec::new();
                self.collect_v3_chunks(*btree_addr, chunk_dims.len(), &mut chunks)?;
                for (offsets, addr, nbytes, filter_mask) in chunks {
                    let raw = self.slice_at(addr, nbytes)?;
                    let unfiltered = apply_filters_reverse(raw, filters, filter_mask, elem_sz)?;
                    copy_chunk_into(
                        &unfiltered,
                        &offsets[..ndims],
                        &chunk_dims[..ndims],
                        dims,
                        elem_sz,
                        &mut out,
                    );
                }
                Ok(out)
            }
            Layout::ChunkedV4 {
                flags,
                chunk_dims,
                idx_type,
                tail,
            } => {
                let ndims = dims.len();
                let cdims = &chunk_dims[..ndims];
                let mut out = vec![0u8; expected_bytes];
                if total_elems == 0 {
                    return Ok(out);
                }
                let filtered = (flags & 0x02) != 0;
                match idx_type {
                    1 => {
                        // Single Chunk
                        let mut cur = 0usize;
                        let (nbytes, mask) = if filtered {
                            let sz = self.read_len(tail, 0)? as usize;
                            let mask = u32::from_le_bytes(
                                tail.get(self.len_size..self.len_size + 4)
                                    .ok_or_else(|| err("truncated v4 single-chunk mask"))?
                                    .try_into()
                                    .unwrap(),
                            );
                            cur = self.len_size + 4;
                            (sz, mask)
                        } else {
                            let chunk_elems: usize = cdims.iter().copied().product();
                            (chunk_elems * elem_sz, 0)
                        };
                        let addr = self.read_off(tail, cur)?;
                        if !self.is_undef(addr) {
                            let raw = self.slice_at(addr, nbytes)?;
                            let unfiltered = apply_filters_reverse(raw, filters, mask, elem_sz)?;
                            let zero_off = vec![0usize; ndims];
                            copy_chunk_into(&unfiltered, &zero_off, cdims, dims, elem_sz, &mut out);
                        }
                    }
                    2 => {
                        // Implicit chunks stored sequentially
                        let base = self.read_off(tail, 0)?;
                        if !self.is_undef(base) {
                            let grid = chunk_grid_dims(dims, cdims);
                            let nchunks: usize = grid.iter().copied().product();
                            let chunk_bytes: usize =
                                cdims.iter().copied().product::<usize>() * elem_sz;
                            for cidx in 0..nchunks {
                                let off = chunk_coords_from_linear(cidx, &grid, cdims);
                                let raw =
                                    self.slice_at(base + (cidx * chunk_bytes) as u64, chunk_bytes)?;
                                copy_chunk_into(raw, &off, cdims, dims, elem_sz, &mut out);
                            }
                        }
                    }
                    3 => {
                        // Fixed Array (`FAHD` -> `FADB`)
                        let _page_bits = tail.first().copied().unwrap_or(10);
                        let fahd_addr = self.read_off(tail, 1)?;
                        let entries =
                            self.read_fixed_array_chunks(fahd_addr, filtered, cdims, elem_sz)?;
                        let grid = chunk_grid_dims(dims, cdims);
                        for (cidx, (addr, nbytes, mask)) in entries.into_iter().enumerate() {
                            if self.is_undef(addr) || nbytes == 0 {
                                continue;
                            }
                            let off = chunk_coords_from_linear(cidx, &grid, cdims);
                            let raw = self.slice_at(addr, nbytes)?;
                            let unfiltered = apply_filters_reverse(raw, filters, mask, elem_sz)?;
                            copy_chunk_into(&unfiltered, &off, cdims, dims, elem_sz, &mut out);
                        }
                    }
                    5 => {
                        // B-tree v2 (`BTHD`) type 10 / 11: 4B node_size + 1B split + 1B merge + off_size addr
                        let _node_sz = tail.first();
                        let bthd_addr = self.read_off(tail, 6)?;
                        let recs = self.collect_btree_v2_records(bthd_addr)?;
                        for rec in recs {
                            let addr = self.read_off(&rec, 0)?;
                            if self.is_undef(addr) {
                                continue;
                            }
                            let mut rcur = self.off_size;
                            let (nbytes, mask) = if filtered {
                                let sz_len =
                                    rec.len().saturating_sub(self.off_size + 4 + ndims * 8);
                                let sz = read_uint(&rec, rcur, sz_len)? as usize;
                                rcur += sz_len;
                                let mask =
                                    u32::from_le_bytes(rec[rcur..rcur + 4].try_into().unwrap());
                                rcur += 4;
                                (sz, mask)
                            } else {
                                let chunk_elems: usize = cdims.iter().copied().product();
                                (chunk_elems * elem_sz, 0)
                            };
                            let mut off = Vec::with_capacity(ndims);
                            for k in 0..ndims {
                                let scaled =
                                    u64::from_le_bytes(rec[rcur..rcur + 8].try_into().unwrap())
                                        as usize;
                                off.push(scaled * cdims[k]);
                                rcur += 8;
                            }
                            let raw = self.slice_at(addr, nbytes)?;
                            let unfiltered = apply_filters_reverse(raw, filters, mask, elem_sz)?;
                            copy_chunk_into(&unfiltered, &off, cdims, dims, elem_sz, &mut out);
                        }
                    }
                    other => {
                        return Err(err(format!(
                            "unsupported HDF5 v4 chunk indexing type {other}"
                        )));
                    }
                }
                Ok(out)
            }
        }
    }

    fn collect_v3_chunks(
        &self,
        addr: u64,
        chunk_ndims: usize,
        out: &mut Vec<(Vec<usize>, u64, usize, u32)>,
    ) -> Result<(), CadError> {
        let off = self.file_off(addr)?;
        if self.bytes.get(off..off + 4) != Some(b"TREE") {
            return Err(err("invalid v3 chunk B-tree signature"));
        }
        let node_type = self.bytes[off + 4];
        let node_level = self.bytes[off + 5];
        let entries = u16::from_le_bytes([self.bytes[off + 6], self.bytes[off + 7]]) as usize;
        if node_type != 1 {
            return Ok(());
        }
        let key_sz = 8 + chunk_ndims * 8;
        let mut cur = off + 8 + 2 * self.off_size;
        for _ in 0..entries {
            let chunk_bytes =
                u32::from_le_bytes(self.bytes[cur..cur + 4].try_into().unwrap()) as usize;
            let filter_mask = u32::from_le_bytes(self.bytes[cur + 4..cur + 8].try_into().unwrap());
            let mut offsets = Vec::with_capacity(chunk_ndims);
            for k in 0..chunk_ndims {
                let ko = cur + 8 + k * 8;
                let v = u64::from_le_bytes(self.bytes[ko..ko + 8].try_into().unwrap()) as usize;
                offsets.push(v);
            }
            cur += key_sz;
            let child = self.read_off(self.bytes, cur)?;
            cur += self.off_size;
            if node_level > 0 {
                self.collect_v3_chunks(child, chunk_ndims, out)?;
            } else {
                out.push((offsets, child, chunk_bytes, filter_mask));
            }
        }
        Ok(())
    }

    fn read_fixed_array_chunks(
        &self,
        fahd_addr: u64,
        filtered: bool,
        cdims: &[usize],
        elem_sz: usize,
    ) -> Result<Vec<(u64, usize, u32)>, CadError> {
        if self.is_undef(fahd_addr) {
            return Ok(Vec::new());
        }
        let off = self.file_off(fahd_addr)?;
        if self.bytes.get(off..off + 4) != Some(b"FAHD") {
            return Err(err("invalid FAHD signature"));
        }
        let entry_sz = self.bytes[off + 6] as usize;
        let page_bits = self.bytes[off + 7] as u32;
        let nelmts = self.read_len(self.bytes, off + 8)? as usize;
        let dblk_addr = self.read_off(self.bytes, off + 8 + self.len_size)?;
        if self.is_undef(dblk_addr) || nelmts == 0 {
            return Ok(Vec::new());
        }

        let doff = self.file_off(dblk_addr)?;
        if self.bytes.get(doff..doff + 4) != Some(b"FADB") {
            return Err(err("invalid FADB signature"));
        }
        let page_size = 1usize.checked_shl(page_bits).unwrap_or(usize::MAX);
        let has_pages = nelmts > page_size;
        let npages = if has_pages {
            nelmts.div_ceil(page_size)
        } else {
            0
        };
        let bitmap_bytes = if has_pages { npages.div_ceil(8) } else { 0 };
        let hdr_sz = 6 + self.off_size + bitmap_bytes;
        let default_chunk_bytes = cdims.iter().copied().product::<usize>() * elem_sz;

        let mut out = Vec::with_capacity(nelmts);
        let sz_bytes = entry_sz.saturating_sub(self.off_size + 4);
        let mut cur = doff + hdr_sz;
        for _ in 0..nelmts {
            let entry = self
                .bytes
                .get(cur..cur + entry_sz)
                .ok_or_else(|| err("truncated FADB chunk entry"))?;
            let addr = self.read_off(entry, 0)?;
            let (nbytes, mask) = if filtered {
                let n = read_uint(entry, self.off_size, sz_bytes)? as usize;
                let m = u32::from_le_bytes(
                    entry[self.off_size + sz_bytes..self.off_size + sz_bytes + 4]
                        .try_into()
                        .unwrap(),
                );
                (n, m)
            } else {
                (default_chunk_bytes, 0)
            };
            out.push((addr, nbytes, mask));
            cur += entry_sz;
        }
        Ok(out)
    }
}

struct FractalHeap {
    #[allow(dead_code)]
    fheap_addr: u64,
    id_len: usize,
    has_filters: bool,
    has_checksum: bool,
    table_width: usize,
    starting_blk_size: usize,
    max_direct_blk_size: usize,
    block_off_bytes: usize,
    root_blk_addr: u64,
    curr_num_rows: usize,
}

fn row_block_size(starting: usize, row: usize) -> usize {
    if row <= 1 {
        starting
    } else {
        starting.checked_shl((row - 1) as u32).unwrap_or(usize::MAX)
    }
}

fn validate_sizes(off_size: usize, len_size: usize) -> Result<(), CadError> {
    if !matches!(off_size, 2 | 4 | 8) || !matches!(len_size, 2 | 4 | 8) {
        return Err(err(format!(
            "unsupported HDF5 offset/length sizes ({off_size}, {len_size})"
        )));
    }
    Ok(())
}

fn read_uint(buf: &[u8], pos: usize, size: usize) -> Result<u64, CadError> {
    let slice = buf.get(pos..pos + size).ok_or_else(|| {
        err(format!(
            "HDF5 integer read out of bounds at {pos}..{}",
            pos + size
        ))
    })?;
    let mut val = 0u64;
    for (i, &b) in slice.iter().enumerate() {
        val |= (b as u64) << (8 * i);
    }
    Ok(val)
}

fn parse_filter_pipeline(p: &[u8]) -> Result<Vec<Filter>, CadError> {
    if p.len() < 2 {
        return Ok(Vec::new());
    }
    let ver = p[0];
    let nfilters = p[1] as usize;
    let mut cur = match ver {
        1 => 8,
        2 => 2,
        _ => return Err(err(format!("unsupported filter pipeline version {ver}"))),
    };
    let mut out = Vec::with_capacity(nfilters);
    for _ in 0..nfilters {
        let id = u16::from_le_bytes([p[cur], p[cur + 1]]);
        let (name_len, n_cd) = match ver {
            1 => {
                let nl = u16::from_le_bytes([p[cur + 2], p[cur + 3]]) as usize;
                let ncd = u16::from_le_bytes([p[cur + 6], p[cur + 7]]) as usize;
                cur += 8;
                (nl, ncd)
            }
            _ => {
                let nl = if id < 256 {
                    0
                } else {
                    let v = u16::from_le_bytes([p[cur + 2], p[cur + 3]]) as usize;
                    cur += 2;
                    v
                };
                let offset = if id < 256 { 4 } else { 2 };
                let ncd = u16::from_le_bytes([p[cur + offset], p[cur + offset + 1]]) as usize;
                cur += offset + 2;
                (nl, ncd)
            }
        };
        let pad = if ver == 1 {
            (name_len + 7) & !7
        } else {
            name_len
        };
        cur += pad;
        let mut cd = Vec::with_capacity(n_cd);
        for _ in 0..n_cd {
            cd.push(u32::from_le_bytes(
                p.get(cur..cur + 4)
                    .ok_or_else(|| err("truncated filter client data"))?
                    .try_into()
                    .unwrap(),
            ));
            cur += 4;
        }
        if ver == 1 && n_cd % 2 == 1 {
            cur += 4;
        }
        out.push(Filter {
            id,
            client_data: cd,
        });
    }
    Ok(out)
}

fn apply_filters_reverse(
    raw: &[u8],
    filters: &[Filter],
    filter_mask: u32,
    default_elem_sz: usize,
) -> Result<Vec<u8>, CadError> {
    let mut buf = raw.to_vec();
    for (idx, f) in filters.iter().enumerate().rev() {
        if idx < 32 && (filter_mask & (1u32 << idx)) != 0 {
            continue;
        }
        match f.id {
            1 => {
                // Deflate (zlib)
                let mut dec = ZlibDecoder::new(&buf[..]);
                let mut next = Vec::new();
                dec.read_to_end(&mut next)
                    .map_err(|e| err(format!("HDF5 deflate decompression failed: {e}")))?;
                buf = next;
            }
            2 => {
                // Byte shuffle
                let step = f
                    .client_data
                    .first()
                    .copied()
                    .unwrap_or(default_elem_sz as u32) as usize;
                if step > 1 && buf.len().is_multiple_of(step) {
                    buf = unshuffle_bytes(&buf, step);
                }
            }
            3 => {
                // Fletcher32 appends 4 checksum bytes at the end
                if buf.len() >= 4 {
                    buf.truncate(buf.len() - 4);
                }
            }
            other => {
                return Err(err(format!("unsupported HDF5 dataset filter id {other}")));
            }
        }
    }
    Ok(buf)
}

fn unshuffle_bytes(src: &[u8], elem_size: usize) -> Vec<u8> {
    let count = src.len() / elem_size;
    let mut dst = vec![0u8; src.len()];
    for i in 0..count {
        for b in 0..elem_size {
            dst[i * elem_size + b] = src[b * count + i];
        }
    }
    dst
}

fn chunk_grid_dims(dims: &[usize], cdims: &[usize]) -> Vec<usize> {
    dims.iter()
        .zip(cdims)
        .map(|(&d, &c)| d.div_ceil(c.max(1)))
        .collect()
}

fn chunk_coords_from_linear(mut idx: usize, grid: &[usize], cdims: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; grid.len()];
    for k in (0..grid.len()).rev() {
        let g = grid[k].max(1);
        coords[k] = (idx % g) * cdims[k];
        idx /= g;
    }
    coords
}

fn copy_chunk_into(
    chunk: &[u8],
    offset: &[usize],
    cdims: &[usize],
    dims: &[usize],
    elem_sz: usize,
    dst: &mut [u8],
) {
    match dims.len() {
        0 => {
            let n = elem_sz.min(chunk.len()).min(dst.len());
            dst[..n].copy_from_slice(&chunk[..n]);
        }
        1 => {
            let valid = dims[0].saturating_sub(offset[0]).min(cdims[0]);
            let src_n = (valid * elem_sz).min(chunk.len());
            let dst_off = offset[0] * elem_sz;
            if dst_off + src_n <= dst.len() {
                dst[dst_off..dst_off + src_n].copy_from_slice(&chunk[..src_n]);
            }
        }
        2 => {
            let rows = dims[0].saturating_sub(offset[0]).min(cdims[0]);
            let cols = dims[1].saturating_sub(offset[1]).min(cdims[1]);
            let copy_row_bytes = cols * elem_sz;
            for r in 0..rows {
                let src_start = r * cdims[1] * elem_sz;
                let dst_start = ((offset[0] + r) * dims[1] + offset[1]) * elem_sz;
                if src_start + copy_row_bytes <= chunk.len()
                    && dst_start + copy_row_bytes <= dst.len()
                {
                    dst[dst_start..dst_start + copy_row_bytes]
                        .copy_from_slice(&chunk[src_start..src_start + copy_row_bytes]);
                }
            }
        }
        _ => {
            let total_chunk: usize = cdims.iter().copied().product();
            let mut strides = vec![1usize; dims.len()];
            for k in (0..dims.len() - 1).rev() {
                strides[k] = strides[k + 1] * dims[k + 1];
            }
            for linear in 0..total_chunk {
                let mut rem = linear;
                let mut dst_elem = 0usize;
                let mut in_bounds = true;
                for k in (0..cdims.len()).rev() {
                    let ck = rem % cdims[k];
                    rem /= cdims[k];
                    let gk = offset[k] + ck;
                    if gk >= dims[k] {
                        in_bounds = false;
                        break;
                    }
                    dst_elem += gk * strides[k];
                }
                if in_bounds {
                    let s = linear * elem_sz;
                    let d = dst_elem * elem_sz;
                    if s + elem_sz <= chunk.len() && d + elem_sz <= dst.len() {
                        dst[d..d + elem_sz].copy_from_slice(&chunk[s..s + elem_sz]);
                    }
                }
            }
        }
    }
}

fn scalar_dtype(dt: &Datatype) -> &Datatype {
    let mut cur = dt;
    while let Datatype::Array { base, .. } = cur {
        cur = base;
    }
    cur
}

fn decode_f64(dt: &Datatype, bytes: &[u8]) -> Result<Vec<f64>, CadError> {
    let base = scalar_dtype(dt);
    let Datatype::Float { size, big_endian } = base else {
        return Err(err(format!("expected float dataset, got {dt:?}")));
    };
    let mut out = Vec::with_capacity(bytes.len() / (*size).max(1));
    match size {
        4 => {
            for &raw in bytes.as_chunks::<4>().0 {
                let v = if *big_endian {
                    f32::from_be_bytes(raw)
                } else {
                    f32::from_le_bytes(raw)
                };
                out.push(v as f64);
            }
        }
        8 => {
            for &raw in bytes.as_chunks::<8>().0 {
                let v = if *big_endian {
                    f64::from_be_bytes(raw)
                } else {
                    f64::from_le_bytes(raw)
                };
                out.push(v);
            }
        }
        other => return Err(err(format!("unsupported HDF5 float size {other}"))),
    }
    Ok(out)
}

fn decode_i64(dt: &Datatype, bytes: &[u8]) -> Result<Vec<i64>, CadError> {
    let base = scalar_dtype(dt);
    match base {
        Datatype::Int {
            size,
            signed,
            big_endian,
        } => {
            let mut out = Vec::with_capacity(bytes.len() / (*size).max(1));
            for c in bytes.chunks_exact(*size) {
                let v = match (*size, *signed) {
                    (1, true) => c[0] as i8 as i64,
                    (1, false) => c[0] as i64,
                    (2, true) => {
                        if *big_endian {
                            i16::from_be_bytes(c.try_into().unwrap()) as i64
                        } else {
                            i16::from_le_bytes(c.try_into().unwrap()) as i64
                        }
                    }
                    (2, false) => {
                        if *big_endian {
                            u16::from_be_bytes(c.try_into().unwrap()) as i64
                        } else {
                            u16::from_le_bytes(c.try_into().unwrap()) as i64
                        }
                    }
                    (4, true) => {
                        if *big_endian {
                            i32::from_be_bytes(c.try_into().unwrap()) as i64
                        } else {
                            i32::from_le_bytes(c.try_into().unwrap()) as i64
                        }
                    }
                    (4, false) => {
                        if *big_endian {
                            u32::from_be_bytes(c.try_into().unwrap()) as i64
                        } else {
                            u32::from_le_bytes(c.try_into().unwrap()) as i64
                        }
                    }
                    (8, true) => {
                        if *big_endian {
                            i64::from_be_bytes(c.try_into().unwrap())
                        } else {
                            i64::from_le_bytes(c.try_into().unwrap())
                        }
                    }
                    (8, false) => {
                        if *big_endian {
                            u64::from_be_bytes(c.try_into().unwrap()) as i64
                        } else {
                            u64::from_le_bytes(c.try_into().unwrap()) as i64
                        }
                    }
                    _ => return Err(err(format!("unsupported int byte size {size}"))),
                };
                out.push(v);
            }
            Ok(out)
        }
        Datatype::Opaque { size } if *size == 8 => {
            let mut out = Vec::with_capacity(bytes.len() / 8);
            for &raw in bytes.as_chunks::<8>().0 {
                out.push(i64::from_le_bytes(raw));
            }
            Ok(out)
        }
        other => Err(err(format!("expected integer dataset, got {other:?}"))),
    }
}

fn decode_u64(dt: &Datatype, bytes: &[u8]) -> Result<Vec<u64>, CadError> {
    let base = scalar_dtype(dt);
    match base {
        Datatype::Int {
            size,
            signed,
            big_endian,
        } => {
            let mut out = Vec::with_capacity(bytes.len() / (*size).max(1));
            for c in bytes.chunks_exact(*size) {
                let v = match (*size, *signed) {
                    (1, true) => c[0] as i8 as i64 as u64,
                    (1, false) => c[0] as u64,
                    (2, true) => {
                        if *big_endian {
                            i16::from_be_bytes(c.try_into().unwrap()) as i64 as u64
                        } else {
                            i16::from_le_bytes(c.try_into().unwrap()) as i64 as u64
                        }
                    }
                    (2, false) => {
                        if *big_endian {
                            u16::from_be_bytes(c.try_into().unwrap()) as u64
                        } else {
                            u16::from_le_bytes(c.try_into().unwrap()) as u64
                        }
                    }
                    (4, true) => {
                        if *big_endian {
                            i32::from_be_bytes(c.try_into().unwrap()) as i64 as u64
                        } else {
                            i32::from_le_bytes(c.try_into().unwrap()) as i64 as u64
                        }
                    }
                    (4, false) => {
                        if *big_endian {
                            u32::from_be_bytes(c.try_into().unwrap()) as u64
                        } else {
                            u32::from_le_bytes(c.try_into().unwrap()) as u64
                        }
                    }
                    (8, true) => {
                        if *big_endian {
                            i64::from_be_bytes(c.try_into().unwrap()) as u64
                        } else {
                            i64::from_le_bytes(c.try_into().unwrap()) as u64
                        }
                    }
                    (8, false) => {
                        if *big_endian {
                            u64::from_be_bytes(c.try_into().unwrap())
                        } else {
                            u64::from_le_bytes(c.try_into().unwrap())
                        }
                    }
                    _ => return Err(err(format!("unsupported uint byte size {size}"))),
                };
                out.push(v);
            }
            Ok(out)
        }
        Datatype::Opaque { size } if *size == 8 => {
            let mut out = Vec::with_capacity(bytes.len() / 8);
            for &raw in bytes.as_chunks::<8>().0 {
                out.push(u64::from_le_bytes(raw));
            }
            Ok(out)
        }
        other => Err(err(format!("expected unsigned int dataset, got {other:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_file() -> Hdf5File<'static> {
        Hdf5File {
            bytes: &[],
            off_size: 8,
            len_size: 8,
            base_addr: 0,
            root_addr: 0,
        }
    }

    #[test]
    fn parse_layout_accepts_hdf5_v5_compact_contiguous_and_chunked() {
        let h5 = dummy_file();

        // Compact v5
        let compact = [5u8, 0, 4, 0, 1, 2, 3, 4];
        match h5.parse_layout(&compact).unwrap() {
            Layout::Compact { data } => assert_eq!(data, vec![1, 2, 3, 4]),
            other => panic!("unexpected layout: {other:?}"),
        }

        // Contiguous v5
        let mut contig = vec![5u8, 1];
        contig.extend_from_slice(&0x1234u64.to_le_bytes());
        contig.extend_from_slice(&512u64.to_le_bytes());
        match h5.parse_layout(&contig).unwrap() {
            Layout::Contiguous { addr, size } => {
                assert_eq!(addr, 0x1234);
                assert_eq!(size, 512);
            }
            other => panic!("unexpected layout: {other:?}"),
        }

        // Chunked v5 with single-chunk filtered index (flags = 0x02, idx_type = 1)
        let mut chunked = vec![
            5u8, 2,    // ver=5, class=2 (chunked)
            0x02, // flags: SINGLE_INDEX_WITH_FILTER
            2,    // ndims
            2,    // 2 bytes per encoded dim
        ];
        chunked.extend_from_slice(&12u16.to_le_bytes());
        chunked.extend_from_slice(&3u16.to_le_bytes());
        chunked.push(1); // idx_type = 1 (single chunk)
        chunked.extend_from_slice(&99u64.to_le_bytes()); // filtered bytes (len_size)
        chunked.extend_from_slice(&0u32.to_le_bytes()); // filter mask
        chunked.extend_from_slice(&0x5678u64.to_le_bytes()); // chunk addr
        match h5.parse_layout(&chunked).unwrap() {
            Layout::ChunkedV4 {
                flags,
                chunk_dims,
                idx_type,
                tail,
            } => {
                assert_eq!(flags, 0x02);
                assert_eq!(chunk_dims, vec![12, 3]);
                assert_eq!(idx_type, 1);
                assert_eq!(tail.len(), 20);
            }
            other => panic!("unexpected layout: {other:?}"),
        }
    }
}
