import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "GeoTrade Intelligence",
  description: "Geopolitical market intelligence dashboard"
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
