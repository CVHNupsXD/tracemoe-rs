use crate::cld::{
    ac_energy_raw, decode_base64url_raw, encode_base64url_raw, flip_horizontal_raw, pack_21_raw,
    similarity_from_l2_sq_raw, unpack_21_raw, CldError, CLD_DIM, CLD_PACKED_BYTES,
};
use crate::define_id_newtype;
use serde::{Deserialize, Serialize};

define_id_newtype!(
    /// AniList media identifier.
    AnilistId(u32)
);
define_id_newtype!(
    /// PostgreSQL `files.id` identifier.
    FileId(u32)
);
define_id_newtype!(
    /// Compact 0-based index into `files.bin`.
    FileIndex(u32)
);
define_id_newtype!(
    /// Unweighted squared Euclidean distance between two 33-D CLD vectors.
    SquaredL2(u32)
);
define_id_newtype!(
    /// Sum of squared AC deviations from the quantized zero center (16).
    AcEnergy(u32)
);

/// Encapsulated 33-dimensional MPEG-7 Color Layout Descriptor vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorLayoutVector([u8; CLD_DIM]);

impl ColorLayoutVector {
    #[inline]
    pub const fn new(raw: [u8; CLD_DIM]) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn as_array(&self) -> &[u8; CLD_DIM] {
        &self.0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    #[inline]
    pub fn pack_21(&self) -> PackedCld {
        PackedCld::new(pack_21_raw(&self.0))
    }

    #[inline]
    pub fn ac_energy(&self) -> AcEnergy {
        AcEnergy::new(ac_energy_raw(&self.0))
    }

    #[inline]
    pub fn flip_horizontal(&self) -> Self {
        Self(flip_horizontal_raw(&self.0))
    }

    #[inline]
    pub fn encode_base64url(&self) -> String {
        encode_base64url_raw(&self.0)
    }

    #[inline]
    pub fn decode_base64url(hash: &str) -> Result<Self, CldError> {
        decode_base64url_raw(hash).map(Self)
    }
}

/// Encapsulated 21-byte lossless packed MPEG-7 CLD (3x6-bit DC + 30x5-bit AC).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedCld([u8; CLD_PACKED_BYTES]);

impl PackedCld {
    #[inline]
    pub const fn new(bytes: [u8; CLD_PACKED_BYTES]) -> Self {
        Self(bytes)
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; CLD_PACKED_BYTES] {
        &self.0
    }

    #[inline]
    pub fn unpack(&self) -> ColorLayoutVector {
        ColorLayoutVector::new(unpack_21_raw(&self.0))
    }
}

/// Normalized `trace.moe` similarity score in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Similarity(f32);

impl Similarity {
    #[inline]
    pub fn from_l2_sq(dist: SquaredL2) -> Self {
        Self(similarity_from_l2_sq_raw(dist.get()))
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        self.0
    }

    #[inline]
    pub fn as_percent(self) -> f32 {
        self.0 * 100.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RawFrame {
    time: f32,
    vector: ColorLayoutVector,
}

impl RawFrame {
    #[inline]
    pub const fn new(time: f32, vector: ColorLayoutVector) -> Self {
        Self { time, vector }
    }

    #[inline]
    pub const fn time(&self) -> f32 {
        self.time
    }

    #[inline]
    pub const fn vector(&self) -> &ColorLayoutVector {
        &self.vector
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FrameSpan {
    from: f32,
    to: f32,
    vector: ColorLayoutVector,
}

impl FrameSpan {
    #[inline]
    pub const fn new(from: f32, to: f32, vector: ColorLayoutVector) -> Self {
        Self { from, to, vector }
    }

    #[inline]
    pub const fn from_sec(&self) -> f32 {
        self.from
    }

    #[inline]
    pub const fn to_sec(&self) -> f32 {
        self.to
    }

    #[inline]
    pub const fn vector(&self) -> &ColorLayoutVector {
        &self.vector
    }

    #[inline]
    pub fn extend_to(&mut self, time: f32) {
        if time > self.to {
            self.to = time;
        }
    }
}
