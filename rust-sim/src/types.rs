//! Core strong newtypes enforcing Classic BattleTech invariants at the type level.

use serde::{Deserialize, Serialize};

/// Hex facing in MegaMek convention: 0=N, 1=NE, 2=SE, 3=S, 4=SW, 5=NW.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Facing(u8);

impl Facing {
    #[inline]
    pub const fn new(raw: u8) -> Self {
        Self(raw % 6)
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    /// Rotate facing by a signed delta (clockwise positive, counter-clockwise negative).
    #[inline]
    pub const fn rotate(self, delta: i8) -> Self {
        let d = (delta as i16).rem_euclid(6) as u8;
        Self((self.0 + d) % 6)
    }
}

/// Biped Mech hit locations in exact MegaMek `Mek.LOC_*` ordering (`0..=7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Location {
    Head = 0,
    CenterTorso = 1,
    RightTorso = 2,
    LeftTorso = 3,
    RightArm = 4,
    LeftArm = 5,
    RightLeg = 6,
    LeftLeg = 7,
}

impl Location {
    pub const ALL: [Location; 8] = [
        Location::Head,
        Location::CenterTorso,
        Location::RightTorso,
        Location::LeftTorso,
        Location::RightArm,
        Location::LeftArm,
        Location::RightLeg,
        Location::LeftLeg,
    ];

    #[inline]
    pub const fn from_u8(idx: u8) -> Option<Self> {
        match idx {
            0 => Some(Location::Head),
            1 => Some(Location::CenterTorso),
            2 => Some(Location::RightTorso),
            3 => Some(Location::LeftTorso),
            4 => Some(Location::RightArm),
            5 => Some(Location::LeftArm),
            6 => Some(Location::RightLeg),
            7 => Some(Location::LeftLeg),
            _ => None,
        }
    }

    /// Classic BattleTech inward damage transfer DAG (Total Warfare p. 122).
    #[inline]
    pub const fn damage_transfer_next(self) -> Option<Location> {
        match self {
            Location::LeftArm | Location::LeftLeg => Some(Location::LeftTorso),
            Location::RightArm | Location::RightLeg => Some(Location::RightTorso),
            Location::LeftTorso | Location::RightTorso => Some(Location::CenterTorso),
            Location::CenterTorso | Location::Head => None,
        }
    }
}
