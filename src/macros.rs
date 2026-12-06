/// Generates an encapsulated strongly-typed newtype wrapper around an integer ID or metric.
#[macro_export]
macro_rules! define_id_newtype {
    ($(#[$meta:meta])* $name:ident($inner:ty)) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize)]
        #[serde(transparent)]
        pub struct $name($inner);

        impl $name {
            #[inline]
            pub const fn new(value: $inner) -> Self {
                Self(value)
            }

            #[inline]
            pub const fn get(self) -> $inner {
                self.0
            }
        }

        impl From<$inner> for $name {
            #[inline]
            fn from(value: $inner) -> Self {
                Self(value)
            }
        }

        impl From<$name> for $inner {
            #[inline]
            fn from(value: $name) -> Self {
                value.0
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                std::fmt::Display::fmt(&self.0, f)
            }
        }
    };
}

/// Generates an encapsulated configuration struct (private fields + getters) and a fluent `*Builder`.
#[macro_export]
macro_rules! define_config_builder {
    (
        $(#[$meta:meta])*
        pub struct $name:ident -> $builder:ident {
            $(
                $(#[$fmeta:meta])*
                $field:ident : $fty:ty = $default:expr
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name {
            $(
                $field: $fty,
            )*
        }

        impl Default for $name {
            fn default() -> Self {
                Self {
                    $(
                        $field: $default,
                    )*
                }
            }
        }

        impl $name {
            pub fn builder() -> $builder {
                $builder::default()
            }

            $(
                $(#[$fmeta])*
                #[inline]
                pub fn $field(&self) -> &$fty {
                    &self.$field
                }
            )*
        }

        #[derive(Debug, Clone)]
        pub struct $builder {
            inner: $name,
        }

        impl Default for $builder {
            fn default() -> Self {
                Self {
                    inner: $name::default(),
                }
            }
        }

        impl $builder {
            $(
                #[inline]
                pub fn $field(mut self, value: $fty) -> Self {
                    self.inner.$field = value;
                    self
                }
            )*

            #[inline]
            pub fn build(self) -> $name {
                self.inner
            }
        }
    };
}

/// Compile-time unrolled 8-subspace Asymmetric Distance Computation (ADC) lookup.
#[macro_export]
macro_rules! pq_unroll_score {
    ($lut:expr, $code:expr) => {{
        $lut[0][usize::from($code[0])]
            + $lut[1][usize::from($code[1])]
            + $lut[2][usize::from($code[2])]
            + $lut[3][usize::from($code[3])]
            + $lut[4][usize::from($code[4])]
            + $lut[5][usize::from($code[5])]
            + $lut[6][usize::from($code[6])]
            + $lut[7][usize::from($code[7])]
    }};
}
